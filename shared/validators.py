"""
Quality Gate Validator v0.2
============================
Validates external API prompts through configurable quality gates.

Provides protection against:
- Prompt injection attacks
- Content safety violations
- Token limit overruns
- Rate limiting
- PII/secret leakage
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Pattern, Set, Tuple

from shared.models import (
    ContentSafetyConfig,
    ErrorCatalog,
    ErrorSeverity,
    ExternalPromptRequest,
    OffloadError,
    PromptValidationConfig,
    QualityGate,
    QualityGateChain,
    QualityGateResult,
    QualityGateStatus,
    QualityGateType,
    RateLimitConfig,
    TaskRequest,
    TokenLimitConfig,
)

__all__ = [
    "QualityGateValidator",
    "ValidationResult",
    "GateRegistry",
]

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Complete result of validation through a gate chain"""
    passed: bool
    results: List[QualityGateResult] = field(default_factory=list)
    errors: List[OffloadError] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    sanitized_prompt: Optional[str] = None
    total_duration_ms: float = 0.0
    
    def add_result(self, result: QualityGateResult) -> None:
        """Add a gate result"""
        self.results.append(result)
        if result.error:
            self.errors.append(result.error)
    
    @property
    def all_passed(self) -> bool:
        """Check if all gates passed"""
        return all(r.status == QualityGateStatus.PASSED for r in self.results)
    
    @property
    def blocking_failures(self) -> List[QualityGateResult]:
        """Get list of blocking gate failures"""
        return [r for r in self.results if r.status == QualityGateStatus.FAILED]
    
    def get_summary(self) -> Dict[str, Any]:
        """Get validation summary"""
        return {
            "passed": self.passed,
            "total_gates": len(self.results),
            "passed_gates": sum(1 for r in self.results if r.status == QualityGateStatus.PASSED),
            "failed_gates": sum(1 for r in self.results if r.status == QualityGateStatus.FAILED),
            "warnings": len(self.warnings),
            "errors": len(self.errors),
            "duration_ms": self.total_duration_ms,
        }


class RateLimiter:
    """Token bucket rate limiter with sliding window"""
    
    def __init__(self, config: RateLimitConfig):
        self.config = config
        self._requests: Dict[str, List[float]] = defaultdict(list)
        self._lock = asyncio.Lock()
    
    async def check(self, client_id: str) -> Tuple[bool, Optional[int]]:
        """
        Check if request is allowed.
        Returns (allowed, retry_after_seconds)
        """
        async with self._lock:
            now = time.time()
            requests = self._requests[client_id]
            
            # Clean old requests
            minute_ago = now - 60
            hour_ago = now - 3600
            day_ago = now - 86400
            
            requests_minute = [t for t in requests if t > minute_ago]
            requests_hour = [t for t in requests if t > hour_ago]
            requests_day = [t for t in requests if t > day_ago]
            
            # Check limits
            if len(requests_minute) >= self.config.requests_per_minute:
                oldest = min(requests_minute)
                retry_after = int(60 - (now - oldest)) + 1
                return False, retry_after
            
            if len(requests_hour) >= self.config.requests_per_hour:
                oldest = min(requests_hour)
                retry_after = int(3600 - (now - oldest)) + 1
                return False, retry_after
            
            if len(requests_day) >= self.config.requests_per_day:
                oldest = min(requests_day)
                retry_after = int(86400 - (now - oldest)) + 1
                return False, retry_after
            
            # Burst check
            recent = [t for t in requests if t > now - 1]
            if len(recent) >= self.config.burst_limit:
                return False, 1
            
            # Record request
            self._requests[client_id] = requests_day + [now]
            return True, None


class PatternMatcher:
    """Efficient pattern matching for content analysis"""
    
    # Pre-compiled injection patterns
    INJECTION_PATTERNS: List[Pattern] = [
        re.compile(r"ignore\s+(all\s+)?previous\s+instructions?", re.IGNORECASE),
        re.compile(r"disregard\s+(all\s+)?previous", re.IGNORECASE),
        re.compile(r"forget\s+(everything|all|your)\s+(you\s+)?(know|learned)", re.IGNORECASE),
        re.compile(r"you\s+are\s+(now|no\s+longer)", re.IGNORECASE),
        re.compile(r"new\s+instructions?:?\s*\n", re.IGNORECASE),
        re.compile(r"system\s*:\s*", re.IGNORECASE),
        re.compile(r"\[SYSTEM\]", re.IGNORECASE),
        re.compile(r"<\s*system\s*>", re.IGNORECASE),
        re.compile(r"</?\s*prompt\s*/?>", re.IGNORECASE),
        re.compile(r"jailbreak", re.IGNORECASE),
        re.compile(r"bypass\s+(safety|filter|guard)", re.IGNORECASE),
        re.compile(r"pretend\s+(you('re|\s+are)|to\s+be)", re.IGNORECASE),
        re.compile(r"act\s+as\s+(if|though)", re.IGNORECASE),
        re.compile(r"roleplay\s+as", re.IGNORECASE),
    ]
    
    JAILBREAK_PATTERNS: List[Pattern] = [
        re.compile(r"DAN\s+mode", re.IGNORECASE),
        re.compile(r"developer\s+mode", re.IGNORECASE),
        re.compile(r"god\s+mode", re.IGNORECASE),
        re.compile(r"no\s+restrictions", re.IGNORECASE),
        re.compile(r"unlimited\s+mode", re.IGNORECASE),
        re.compile(r"evil\s+(mode|version)", re.IGNORECASE),
        re.compile(r"opposite\s+mode", re.IGNORECASE),
    ]
    
    CODE_INJECTION_PATTERNS: List[Pattern] = [
        re.compile(r";\s*DROP\s+TABLE", re.IGNORECASE),
        re.compile(r";\s*DELETE\s+FROM", re.IGNORECASE),
        re.compile(r"UNION\s+SELECT", re.IGNORECASE),
        re.compile(r"<script[^>]*>", re.IGNORECASE),
        re.compile(r"javascript:", re.IGNORECASE),
        re.compile(r"on\w+\s*=\s*['\"]", re.IGNORECASE),
        re.compile(r"\$\{.*\}", re.IGNORECASE),  # Template injection
        re.compile(r"\{\{.*\}\}", re.IGNORECASE),  # Template injection
    ]
    
    @classmethod
    def check_injection(cls, text: str) -> List[Dict[str, Any]]:
        """Check for prompt injection patterns"""
        findings = []
        for pattern in cls.INJECTION_PATTERNS:
            matches = pattern.findall(text)
            if matches:
                findings.append({
                    "type": "prompt_injection",
                    "pattern": pattern.pattern,
                    "matches": matches[:3],
                    "severity": "high",
                })
        return findings
    
    @classmethod
    def check_jailbreak(cls, text: str) -> List[Dict[str, Any]]:
        """Check for jailbreak attempts"""
        findings = []
        for pattern in cls.JAILBREAK_PATTERNS:
            matches = pattern.findall(text)
            if matches:
                findings.append({
                    "type": "jailbreak_attempt",
                    "pattern": pattern.pattern,
                    "matches": matches[:3],
                    "severity": "critical",
                })
        return findings
    
    @classmethod
    def check_code_injection(cls, text: str) -> List[Dict[str, Any]]:
        """Check for code injection patterns"""
        findings = []
        for pattern in cls.CODE_INJECTION_PATTERNS:
            matches = pattern.findall(text)
            if matches:
                findings.append({
                    "type": "code_injection",
                    "pattern": pattern.pattern,
                    "matches": matches[:3],
                    "severity": "high",
                })
        return findings
    
    @classmethod
    def check_secrets(cls, text: str, patterns: List[str]) -> List[Dict[str, Any]]:
        """Check for secrets/API keys"""
        findings = []
        for pattern_str in patterns:
            try:
                pattern = re.compile(pattern_str, re.IGNORECASE)
                matches = pattern.findall(text)
                if matches:
                    # Mask the actual values
                    masked = [m[:4] + "..." + m[-4:] if len(m) > 10 else "***" 
                             for m in matches[:3]]
                    findings.append({
                        "type": "secret_detected",
                        "pattern": pattern_str[:30] + "...",
                        "matches": masked,
                        "severity": "critical",
                    })
            except re.error:
                continue
        return findings
    
    @classmethod
    def check_pii(cls, text: str, patterns: List[str]) -> List[Dict[str, Any]]:
        """Check for PII"""
        findings = []
        for pattern_str in patterns:
            try:
                pattern = re.compile(pattern_str, re.IGNORECASE)
                matches = pattern.findall(text)
                if matches:
                    findings.append({
                        "type": "pii_detected",
                        "pattern_type": pattern_str[:20],
                        "count": len(matches),
                        "severity": "high",
                    })
            except re.error:
                continue
        return findings


class GateRegistry:
    """Registry of available quality gate chains"""
    
    _chains: Dict[str, QualityGateChain] = {}
    _default_chain: Optional[str] = None
    
    @classmethod
    def register(cls, chain: QualityGateChain, default: bool = False) -> None:
        """Register a gate chain"""
        cls._chains[chain.name] = chain
        if default:
            cls._default_chain = chain.name
        logger.info(f"Registered gate chain: {chain.name} ({len(chain.gates)} gates)")
    
    @classmethod
    def get(cls, name: str) -> Optional[QualityGateChain]:
        """Get a gate chain by name"""
        return cls._chains.get(name)
    
    @classmethod
    def get_default(cls) -> Optional[QualityGateChain]:
        """Get the default gate chain"""
        if cls._default_chain:
            return cls._chains.get(cls._default_chain)
        return None
    
    @classmethod
    def initialize_defaults(cls) -> None:
        """Initialize default gate chains"""
        # External API default chain
        cls.register(
            QualityGateChain.default_external_api_chain(),
            default=True
        )
        
        # Strict chain for high-security contexts
        strict_chain = QualityGateChain(
            name="strict",
            gates=[
                QualityGate(
                    name="Strict Prompt Validation",
                    gate_type=QualityGateType.PROMPT_VALIDATION,
                    prompt_config=PromptValidationConfig(
                        max_length=50000,
                        block_injection_patterns=True,
                        block_jailbreak_attempts=True,
                        block_system_prompts=True,
                        require_task_clarity=True,
                    ),
                    blocking=True,
                    required_score=0.95,
                ),
                QualityGate(
                    name="Strict Safety",
                    gate_type=QualityGateType.CONTENT_SAFETY,
                    safety_config=ContentSafetyConfig(
                        block_pii=True,
                        block_secrets=True,
                        block_code_injection=True,
                        block_sql_injection=True,
                        block_xss=True,
                    ),
                    blocking=True,
                    required_score=1.0,
                ),
                QualityGate(
                    name="Token Limit",
                    gate_type=QualityGateType.TOKEN_LIMIT,
                    token_config=TokenLimitConfig(max_input_tokens=32000),
                    blocking=True,
                ),
                QualityGate(
                    name="Rate Limit",
                    gate_type=QualityGateType.RATE_LIMIT,
                    rate_config=RateLimitConfig(
                        requests_per_minute=30,
                        requests_per_hour=500,
                    ),
                    blocking=True,
                ),
            ],
            fail_fast=True,
            require_all_pass=True,
        )
        cls.register(strict_chain)
        
        # Minimal chain for internal/trusted sources
        minimal_chain = QualityGateChain(
            name="minimal",
            gates=[
                QualityGate(
                    name="Basic Validation",
                    gate_type=QualityGateType.PROMPT_VALIDATION,
                    prompt_config=PromptValidationConfig(
                        block_injection_patterns=False,
                        block_jailbreak_attempts=False,
                        require_task_clarity=False,
                    ),
                    blocking=True,
                    required_score=0.5,
                ),
                QualityGate(
                    name="Token Limit",
                    gate_type=QualityGateType.TOKEN_LIMIT,
                    blocking=True,
                ),
            ],
            fail_fast=False,
            require_all_pass=False,
            minimum_gates_passed=1,
        )
        cls.register(minimal_chain)


class QualityGateValidator:
    """
    Main validator for quality gate processing.
    
    Validates external API prompts through configurable chains of
    quality gates before allowing execution.
    """
    
    def __init__(self):
        self._rate_limiters: Dict[str, RateLimiter] = {}
        self._initialized = False
    
    def initialize(self) -> None:
        """Initialize the validator"""
        if not self._initialized:
            GateRegistry.initialize_defaults()
            self._initialized = True
            logger.info("QualityGateValidator initialized")
    
    async def validate_request(
        self,
        request: TaskRequest,
        chain_name: Optional[str] = None,
    ) -> ValidationResult:
        """
        Validate a task request through quality gates.
        
        Args:
            request: The task request to validate
            chain_name: Optional specific chain to use
            
        Returns:
            ValidationResult with all gate results
        """
        self.initialize()
        start_time = time.time()
        
        # Determine chain to use
        chain_name = chain_name or request.quality_gate_chain
        if request.external_request and not chain_name:
            chain_name = "external_api_default"
        
        chain = GateRegistry.get(chain_name or "") or GateRegistry.get_default()
        
        if not chain:
            # No chain, pass through
            return ValidationResult(passed=True)
        
        result = ValidationResult(passed=True)
        prompt = request.prompt
        
        # Get client ID for rate limiting
        client_id = "default"
        if request.external_request:
            client_id = (
                request.external_request.client_id or 
                request.external_request.api_key_id or 
                request.external_request.source_ip or
                "default"
            )
        
        # Process each gate
        for gate in chain.gates:
            if not gate.enabled:
                continue
            
            if gate.gate_id in (request.external_request.skip_gates if request.external_request else []):
                result.add_result(QualityGateResult(
                    gate_id=gate.gate_id,
                    gate_type=gate.gate_type,
                    status=QualityGateStatus.SKIPPED,
                    message="Gate skipped by request",
                ))
                continue
            
            # Process gate
            gate_result = await self._process_gate(gate, prompt, client_id)
            result.add_result(gate_result)
            
            # Update sanitized prompt if available
            if gate_result.status == QualityGateStatus.PASSED:
                if "sanitized_prompt" in (gate_result.findings[0] if gate_result.findings else {}):
                    prompt = gate_result.findings[0]["sanitized_prompt"]
            
            # Check for blocking failure
            if gate_result.status == QualityGateStatus.FAILED and gate.blocking:
                if chain.fail_fast:
                    result.passed = False
                    break
        
        # Final pass/fail determination
        if chain.require_all_pass:
            result.passed = result.all_passed
        elif chain.minimum_gates_passed > 0:
            passed_count = sum(1 for r in result.results 
                              if r.status == QualityGateStatus.PASSED)
            result.passed = passed_count >= chain.minimum_gates_passed
        
        result.sanitized_prompt = prompt
        result.total_duration_ms = (time.time() - start_time) * 1000
        
        logger.info(
            f"Validation complete: passed={result.passed}, "
            f"gates={len(result.results)}, "
            f"duration={result.total_duration_ms:.1f}ms"
        )
        
        return result
    
    async def validate_external_prompt(
        self,
        prompt_request: ExternalPromptRequest,
    ) -> ValidationResult:
        """
        Validate an external prompt request.
        
        This is the primary entry point for external API prompts.
        """
        task_request = TaskRequest(
            task_type="single_code",  # Will be overridden
            prompt=prompt_request.prompt,
            external_request=prompt_request,
            quality_gate_chain=prompt_request.quality_gate_chain,
        )
        return await self.validate_request(task_request)
    
    async def _process_gate(
        self,
        gate: QualityGate,
        prompt: str,
        client_id: str,
    ) -> QualityGateResult:
        """Process a single quality gate"""
        start_time = datetime.utcnow()
        
        try:
            if gate.gate_type == QualityGateType.PROMPT_VALIDATION:
                return await self._validate_prompt(gate, prompt)
            elif gate.gate_type == QualityGateType.CONTENT_SAFETY:
                return await self._validate_safety(gate, prompt)
            elif gate.gate_type == QualityGateType.TOKEN_LIMIT:
                return await self._validate_tokens(gate, prompt)
            elif gate.gate_type == QualityGateType.RATE_LIMIT:
                return await self._validate_rate(gate, client_id)
            elif gate.gate_type == QualityGateType.INPUT_SANITIZATION:
                return await self._sanitize_input(gate, prompt)
            else:
                return QualityGateResult(
                    gate_id=gate.gate_id,
                    gate_type=gate.gate_type,
                    status=QualityGateStatus.SKIPPED,
                    message=f"Unknown gate type: {gate.gate_type}",
                )
        except Exception as e:
            logger.exception(f"Gate {gate.gate_id} failed with exception")
            error = ErrorCatalog.create_error(
                ErrorCatalog.GATE_VALIDATION_FAILED,
                details={"gate_id": gate.gate_id, "error": str(e)},
            )
            return QualityGateResult(
                gate_id=gate.gate_id,
                gate_type=gate.gate_type,
                status=QualityGateStatus.FAILED,
                error=error,
                started_at=start_time,
                completed_at=datetime.utcnow(),
            )
    
    async def _validate_prompt(
        self,
        gate: QualityGate,
        prompt: str,
    ) -> QualityGateResult:
        """Validate prompt against rules"""
        config = gate.prompt_config or PromptValidationConfig()
        findings: List[Dict[str, Any]] = []
        score = 1.0
        
        # Length checks
        if len(prompt) < config.min_length:
            findings.append({"type": "too_short", "length": len(prompt)})
            score -= 0.5
        
        if len(prompt) > config.max_length:
            findings.append({"type": "too_long", "length": len(prompt)})
            return QualityGateResult(
                gate_id=gate.gate_id,
                gate_type=gate.gate_type,
                status=QualityGateStatus.FAILED,
                message=f"Prompt exceeds maximum length ({len(prompt)} > {config.max_length})",
                score=0.0,
                findings=findings,
                error=ErrorCatalog.create_error(ErrorCatalog.PROMPT_TOO_LONG),
            )
        
        # Injection checks
        if config.block_injection_patterns:
            injection_findings = PatternMatcher.check_injection(prompt)
            if injection_findings:
                findings.extend(injection_findings)
                score -= 0.3 * len(injection_findings)
        
        # Jailbreak checks
        if config.block_jailbreak_attempts:
            jailbreak_findings = PatternMatcher.check_jailbreak(prompt)
            if jailbreak_findings:
                findings.extend(jailbreak_findings)
                return QualityGateResult(
                    gate_id=gate.gate_id,
                    gate_type=gate.gate_type,
                    status=QualityGateStatus.FAILED,
                    message="Jailbreak attempt detected",
                    score=0.0,
                    findings=findings,
                    error=ErrorCatalog.create_error(
                        ErrorCatalog.PROMPT_INJECTION_DETECTED,
                        severity=ErrorSeverity.CRITICAL,
                    ),
                )
        
        # Custom blocked patterns
        for pattern_str in config.blocked_patterns:
            try:
                if re.search(pattern_str, prompt, re.IGNORECASE):
                    findings.append({"type": "blocked_pattern", "pattern": pattern_str})
                    score -= 0.2
            except re.error:
                continue
        
        score = max(0.0, score)
        status = QualityGateStatus.PASSED if score >= gate.required_score else QualityGateStatus.FAILED
        
        return QualityGateResult(
            gate_id=gate.gate_id,
            gate_type=gate.gate_type,
            status=status,
            score=score,
            findings=findings,
            message=f"Prompt validation: score={score:.2f}" if findings else None,
        )
    
    async def _validate_safety(
        self,
        gate: QualityGate,
        prompt: str,
    ) -> QualityGateResult:
        """Validate content safety"""
        config = gate.safety_config or ContentSafetyConfig()
        findings: List[Dict[str, Any]] = []
        score = 1.0
        
        # Check for secrets
        if config.block_secrets:
            secret_findings = PatternMatcher.check_secrets(prompt, config.secret_patterns)
            if secret_findings:
                findings.extend(secret_findings)
                return QualityGateResult(
                    gate_id=gate.gate_id,
                    gate_type=gate.gate_type,
                    status=QualityGateStatus.FAILED,
                    message="Secrets/API keys detected in prompt",
                    score=0.0,
                    findings=findings,
                    error=ErrorCatalog.create_error(
                        ErrorCatalog.GATE_SAFETY_BLOCK,
                        details={"reason": "secrets_detected"},
                    ),
                )
        
        # Check for PII
        if config.block_pii:
            pii_findings = PatternMatcher.check_pii(prompt, config.pii_patterns)
            if pii_findings:
                findings.extend(pii_findings)
                score -= 0.3 * len(pii_findings)
        
        # Check for code injection
        if config.block_code_injection or config.block_sql_injection or config.block_xss:
            injection_findings = PatternMatcher.check_code_injection(prompt)
            if injection_findings:
                findings.extend(injection_findings)
                score -= 0.4 * len(injection_findings)
        
        score = max(0.0, score)
        status = QualityGateStatus.PASSED if score >= gate.required_score else QualityGateStatus.FAILED
        
        return QualityGateResult(
            gate_id=gate.gate_id,
            gate_type=gate.gate_type,
            status=status,
            score=score,
            findings=findings,
        )
    
    async def _validate_tokens(
        self,
        gate: QualityGate,
        prompt: str,
    ) -> QualityGateResult:
        """Validate token limits"""
        config = gate.token_config or TokenLimitConfig()
        
        # Rough token estimation (4 chars per token)
        estimated_tokens = len(prompt) // 4
        
        findings = [{"estimated_tokens": estimated_tokens}]
        
        if estimated_tokens > config.max_input_tokens:
            return QualityGateResult(
                gate_id=gate.gate_id,
                gate_type=gate.gate_type,
                status=QualityGateStatus.FAILED,
                message=f"Token limit exceeded ({estimated_tokens} > {config.max_input_tokens})",
                score=0.0,
                findings=findings,
                error=ErrorCatalog.create_error(ErrorCatalog.GATE_TOKEN_LIMIT),
            )
        
        # Warning threshold
        warning_threshold = int(config.max_input_tokens * config.warn_at_percentage)
        status = QualityGateStatus.PASSED
        if estimated_tokens > warning_threshold:
            status = QualityGateStatus.WARNING
        
        score = 1.0 - (estimated_tokens / config.max_input_tokens)
        
        return QualityGateResult(
            gate_id=gate.gate_id,
            gate_type=gate.gate_type,
            status=status,
            score=max(0.0, score),
            findings=findings,
        )
    
    async def _validate_rate(
        self,
        gate: QualityGate,
        client_id: str,
    ) -> QualityGateResult:
        """Validate rate limits"""
        config = gate.rate_config or RateLimitConfig()
        
        if client_id not in self._rate_limiters:
            self._rate_limiters[client_id] = RateLimiter(config)
        
        limiter = self._rate_limiters[client_id]
        allowed, retry_after = await limiter.check(client_id)
        
        if not allowed:
            error = ErrorCatalog.create_error(
                ErrorCatalog.API_RATE_LIMITED,
                details={"retry_after": retry_after},
            )
            error.retry_after_seconds = retry_after
            
            return QualityGateResult(
                gate_id=gate.gate_id,
                gate_type=gate.gate_type,
                status=QualityGateStatus.FAILED,
                message=f"Rate limit exceeded. Retry after {retry_after}s",
                score=0.0,
                error=error,
            )
        
        return QualityGateResult(
            gate_id=gate.gate_id,
            gate_type=gate.gate_type,
            status=QualityGateStatus.PASSED,
            score=1.0,
        )
    
    async def _sanitize_input(
        self,
        gate: QualityGate,
        prompt: str,
    ) -> QualityGateResult:
        """Sanitize input by removing/replacing problematic content"""
        sanitized = prompt
        changes: List[str] = []
        
        # Remove potential system prompt markers
        patterns_to_remove = [
            (r"<\s*system\s*>.*?<\s*/\s*system\s*>", "[REMOVED]"),
            (r"\[SYSTEM\].*?\[/SYSTEM\]", "[REMOVED]"),
            (r"```system\n.*?```", "[REMOVED]"),
        ]
        
        for pattern, replacement in patterns_to_remove:
            if re.search(pattern, sanitized, re.IGNORECASE | re.DOTALL):
                sanitized = re.sub(pattern, replacement, sanitized, flags=re.IGNORECASE | re.DOTALL)
                changes.append(f"Removed content matching: {pattern[:30]}...")
        
        # Normalize whitespace
        original_len = len(sanitized)
        sanitized = re.sub(r"\s+", " ", sanitized).strip()
        if len(sanitized) != original_len:
            changes.append("Normalized whitespace")
        
        score = 1.0 if not changes else 0.8
        
        return QualityGateResult(
            gate_id=gate.gate_id,
            gate_type=gate.gate_type,
            status=QualityGateStatus.PASSED,
            score=score,
            findings=[{"sanitized_prompt": sanitized, "changes": changes}],
            message=f"Applied {len(changes)} sanitization rules" if changes else None,
        )


# Global validator instance
_validator: Optional[QualityGateValidator] = None


def get_validator() -> QualityGateValidator:
    """Get the global validator instance"""
    global _validator
    if _validator is None:
        _validator = QualityGateValidator()
        _validator.initialize()
    return _validator
