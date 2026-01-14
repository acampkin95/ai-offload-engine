"""
Cost Optimizer v0.2
===================
API cost reduction through intelligent optimization.

Techniques:
1. Prompt Compression - Reduce input tokens
2. Model Routing - Route to cheaper models when appropriate
3. Token Budgeting - Enforce spending limits
4. Response Streaming - Fail fast on bad responses
5. Batch Optimization - Group similar requests
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

__all__ = [
    "CostOptimizer",
    "CostConfig",
    "PromptCompressor",
    "ModelRouter",
    "TokenBudget",
    "OptimizationResult",
    "ModelPricing",
    "TaskComplexity",
    "CompressionResult",
    "get_optimizer",
]

logger = logging.getLogger(__name__)


# =============================================================================
# PRICING DATA
# =============================================================================

class ModelPricing:
    """Pricing per 1M tokens (as of 2024)"""
    
    PRICING: Dict[str, Dict[str, float]] = {
        # Claude models
        "claude_opus_4.5": {"input": 15.00, "output": 75.00},
        "claude_sonnet_4.5": {"input": 3.00, "output": 15.00},
        "claude_haiku_3.5": {"input": 0.25, "output": 1.25},
        
        # DeepInfra
        "deepinfra_qwen3": {"input": 0.20, "output": 0.60},
        "deepinfra_llama": {"input": 0.20, "output": 0.60},
        
        # Perplexity
        "perplexity_sonar": {"input": 1.00, "output": 1.00},
        "perplexity_deep": {"input": 2.00, "output": 8.00},
    }
    
    @classmethod
    def get_cost(
        cls,
        provider: str,
        input_tokens: int,
        output_tokens: int,
    ) -> float:
        """Calculate cost for token usage"""
        pricing = cls.PRICING.get(provider, {"input": 1.0, "output": 2.0})
        
        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]
        
        return input_cost + output_cost
    
    @classmethod
    def get_cheaper_alternative(cls, provider: str) -> Optional[str]:
        """Get a cheaper alternative to the given provider"""
        alternatives = {
            "claude_opus_4.5": "claude_sonnet_4.5",
            "claude_sonnet_4.5": "deepinfra_qwen3",
            "perplexity_deep": "perplexity_sonar",
        }
        return alternatives.get(provider)


class TaskComplexity(str, Enum):
    """Task complexity levels for routing"""
    TRIVIAL = "trivial"      # Simple lookup, formatting
    SIMPLE = "simple"        # Basic generation
    MODERATE = "moderate"    # Multi-step reasoning
    COMPLEX = "complex"      # Deep analysis
    EXPERT = "expert"        # Maximum capability needed


# =============================================================================
# PROMPT COMPRESSION
# =============================================================================

@dataclass
class CompressionResult:
    """Result of prompt compression"""
    original: str
    compressed: str
    original_tokens: int
    compressed_tokens: int
    compression_ratio: float
    techniques_applied: List[str]
    
    @property
    def tokens_saved(self) -> int:
        return self.original_tokens - self.compressed_tokens
    
    @property
    def cost_reduction(self) -> float:
        """Estimated cost reduction percentage"""
        return 1 - (self.compressed_tokens / max(self.original_tokens, 1))


class PromptCompressor:
    """
    Compress prompts to reduce token usage.
    
    Techniques:
    - Remove redundant whitespace
    - Abbreviate common patterns
    - Remove filler words
    - Truncate context
    - Deduplicate content
    """
    
    # Common abbreviations
    ABBREVIATIONS: Dict[str, str] = {
        "function": "fn",
        "variable": "var",
        "parameter": "param",
        "configuration": "config",
        "implementation": "impl",
        "documentation": "docs",
        "application": "app",
        "development": "dev",
        "environment": "env",
        "authentication": "auth",
        "authorization": "authz",
        "information": "info",
        "specification": "spec",
        "repository": "repo",
        "dependencies": "deps",
        "requirements": "reqs",
    }
    
    # Filler words to remove
    FILLER_WORDS: List[str] = [
        "please", "kindly", "basically", "actually", "really",
        "very", "quite", "rather", "somewhat", "perhaps",
        "I think", "I believe", "In my opinion", "As you know",
        "It seems like", "I was wondering if",
    ]
    
    # Patterns to compress
    COMPRESSION_PATTERNS: List[Tuple[str, str]] = [
        (r"\n\s*\n\s*\n+", "\n\n"),  # Multiple blank lines
        (r"[ \t]+", " "),  # Multiple spaces
        (r"^\s+", ""),  # Leading whitespace per line
        (r"\s+$", ""),  # Trailing whitespace per line
    ]
    
    def __init__(
        self,
        max_context_tokens: int = 16000,
        aggressive: bool = False,
    ):
        self.max_context_tokens = max_context_tokens
        self.aggressive = aggressive
    
    def compress(
        self,
        prompt: str,
        preserve_code: bool = True,
    ) -> CompressionResult:
        """
        Compress prompt using multiple techniques.
        """
        techniques = []
        compressed = prompt
        
        # Estimate original tokens
        original_tokens = self._estimate_tokens(prompt)
        
        # Extract code blocks to preserve
        code_blocks: List[str] = []
        if preserve_code:
            code_pattern = r"```[\s\S]*?```"
            code_blocks = re.findall(code_pattern, compressed)
            for i, block in enumerate(code_blocks):
                compressed = compressed.replace(block, f"__CODE_BLOCK_{i}__")
        
        # Apply compression patterns
        for pattern, replacement in self.COMPRESSION_PATTERNS:
            if re.search(pattern, compressed):
                compressed = re.sub(pattern, replacement, compressed, flags=re.MULTILINE)
                techniques.append("whitespace_normalize")
        
        # Remove filler words (if aggressive)
        if self.aggressive:
            for filler in self.FILLER_WORDS:
                if filler.lower() in compressed.lower():
                    compressed = re.sub(
                        rf"\b{re.escape(filler)}\b\s*",
                        "",
                        compressed,
                        flags=re.IGNORECASE
                    )
            if "filler_removal" not in techniques:
                techniques.append("filler_removal")
        
        # Apply abbreviations (if aggressive)
        if self.aggressive:
            for full, abbr in self.ABBREVIATIONS.items():
                if full in compressed.lower():
                    compressed = re.sub(
                        rf"\b{full}\b",
                        abbr,
                        compressed,
                        flags=re.IGNORECASE
                    )
            if "abbreviation" not in techniques:
                techniques.append("abbreviation")
        
        # Restore code blocks
        for i, block in enumerate(code_blocks):
            compressed = compressed.replace(f"__CODE_BLOCK_{i}__", block)
        
        # Truncate if still too long
        compressed_tokens = self._estimate_tokens(compressed)
        if compressed_tokens > self.max_context_tokens:
            compressed = self._truncate(compressed, self.max_context_tokens)
            techniques.append("truncation")
            compressed_tokens = self._estimate_tokens(compressed)
        
        # Deduplicate lines (if aggressive)
        if self.aggressive:
            lines = compressed.split("\n")
            seen = set()
            unique_lines = []
            for line in lines:
                line_key = line.strip().lower()
                if line_key and line_key not in seen:
                    seen.add(line_key)
                    unique_lines.append(line)
                elif not line_key:
                    unique_lines.append(line)
            
            if len(unique_lines) < len(lines):
                compressed = "\n".join(unique_lines)
                techniques.append("deduplication")
        
        compressed_tokens = self._estimate_tokens(compressed)
        
        return CompressionResult(
            original=prompt,
            compressed=compressed,
            original_tokens=original_tokens,
            compressed_tokens=compressed_tokens,
            compression_ratio=compressed_tokens / max(original_tokens, 1),
            techniques_applied=list(set(techniques)),
        )
    
    def _estimate_tokens(self, text: str) -> int:
        """Rough token estimation (4 chars per token)"""
        return len(text) // 4
    
    def _truncate(self, text: str, max_tokens: int) -> str:
        """Truncate text to max tokens"""
        max_chars = max_tokens * 4
        if len(text) <= max_chars:
            return text
        
        # Try to truncate at a natural boundary
        truncated = text[:max_chars]
        
        # Find last paragraph break
        last_para = truncated.rfind("\n\n")
        if last_para > max_chars * 0.8:
            return truncated[:last_para] + "\n\n[truncated]"
        
        # Find last sentence
        last_sentence = max(
            truncated.rfind(". "),
            truncated.rfind(".\n"),
        )
        if last_sentence > max_chars * 0.8:
            return truncated[:last_sentence + 1] + "\n[truncated]"
        
        return truncated + "...[truncated]"


# =============================================================================
# MODEL ROUTING
# =============================================================================

class ModelRouter:
    """
    Route tasks to appropriate models based on complexity.
    
    Goals:
    - Use cheaper models for simpler tasks
    - Reserve expensive models for complex work
    - Balance cost vs quality
    """
    
    # Complexity indicators
    COMPLEXITY_INDICATORS: Dict[TaskComplexity, List[str]] = {
        TaskComplexity.TRIVIAL: [
            "format", "convert", "list", "count", "translate simple",
        ],
        TaskComplexity.SIMPLE: [
            "summarize", "explain simply", "write basic", "answer quick",
        ],
        TaskComplexity.MODERATE: [
            "analyze", "compare", "design", "implement", "debug",
        ],
        TaskComplexity.COMPLEX: [
            "architect", "optimize", "refactor complex", "security audit",
        ],
        TaskComplexity.EXPERT: [
            "research deeply", "novel solution", "complex reasoning",
            "multi-step analysis", "expert review",
        ],
    }
    
    # Model recommendations by complexity
    MODEL_RECOMMENDATIONS: Dict[TaskComplexity, List[str]] = {
        TaskComplexity.TRIVIAL: [
            "deepinfra_llama",
            "deepinfra_qwen3",
        ],
        TaskComplexity.SIMPLE: [
            "deepinfra_qwen3",
            "claude_haiku_3.5",
        ],
        TaskComplexity.MODERATE: [
            "claude_sonnet_4.5",
            "deepinfra_qwen3",
        ],
        TaskComplexity.COMPLEX: [
            "claude_sonnet_4.5",
            "claude_opus_4.5",
        ],
        TaskComplexity.EXPERT: [
            "claude_opus_4.5",
        ],
    }
    
    def __init__(self, prefer_cheap: bool = True):
        self.prefer_cheap = prefer_cheap
    
    def assess_complexity(self, prompt: str, task_type: str = "") -> TaskComplexity:
        """Assess task complexity from prompt and type"""
        prompt_lower = prompt.lower()
        task_lower = task_type.lower()
        combined = f"{prompt_lower} {task_lower}"
        
        # Check indicators from most complex to simplest
        for complexity in reversed(TaskComplexity):
            indicators = self.COMPLEXITY_INDICATORS.get(complexity, [])
            for indicator in indicators:
                if indicator in combined:
                    return complexity
        
        # Default based on prompt length
        tokens = len(prompt) // 4
        if tokens < 100:
            return TaskComplexity.SIMPLE
        elif tokens < 500:
            return TaskComplexity.MODERATE
        elif tokens < 2000:
            return TaskComplexity.COMPLEX
        else:
            return TaskComplexity.EXPERT
    
    def recommend_model(
        self,
        prompt: str,
        task_type: str = "",
        preferred_provider: Optional[str] = None,
        budget_remaining: Optional[float] = None,
    ) -> Tuple[str, TaskComplexity, str]:
        """
        Recommend optimal model for task.
        
        Returns (recommended_model, complexity, reason).
        """
        complexity = self.assess_complexity(prompt, task_type)
        recommendations = self.MODEL_RECOMMENDATIONS.get(complexity, [])
        
        if not recommendations:
            return preferred_provider or "claude_sonnet_4.5", complexity, "No recommendation"
        
        # Check budget constraints
        if budget_remaining is not None and budget_remaining < 0.01:
            # Very low budget, force cheapest
            return "deepinfra_llama", complexity, "Budget constraint"
        
        # Prefer cheaper option if enabled
        if self.prefer_cheap:
            # Sort by input cost
            recommendations = sorted(
                recommendations,
                key=lambda m: ModelPricing.PRICING.get(m, {}).get("input", 999)
            )
        
        recommended = recommendations[0]
        
        # Check if preferred provider is acceptable
        if preferred_provider and preferred_provider in recommendations:
            recommended = preferred_provider
            reason = f"Using preferred: {preferred_provider}"
        else:
            reason = f"Cost-optimized for {complexity.value} task"
        
        return recommended, complexity, reason
    
    def can_downgrade(
        self,
        current_model: str,
        error_rate: float = 0.0,
    ) -> Optional[str]:
        """
        Check if we can downgrade to a cheaper model.
        
        Returns cheaper alternative if error rate is low.
        """
        if error_rate > 0.1:  # 10% error rate, don't downgrade
            return None
        
        return ModelPricing.get_cheaper_alternative(current_model)


# =============================================================================
# TOKEN BUDGETING
# =============================================================================

@dataclass
class BudgetPeriod:
    """Budget tracking for a period"""
    period_start: datetime
    period_end: datetime
    budget_limit: float
    spent: float = 0.0
    tokens_used: int = 0
    requests: int = 0
    
    @property
    def remaining(self) -> float:
        return max(0, self.budget_limit - self.spent)
    
    @property
    def utilization(self) -> float:
        return self.spent / max(self.budget_limit, 0.001)
    
    def is_expired(self) -> bool:
        return datetime.utcnow() > self.period_end


class TokenBudget:
    """
    Track and enforce token/cost budgets.
    
    Features:
    - Hourly/daily/monthly budgets
    - Per-project budgets
    - Alerts at thresholds
    - Automatic throttling
    """
    
    def __init__(
        self,
        hourly_limit: float = 10.0,
        daily_limit: float = 100.0,
        monthly_limit: float = 1000.0,
        alert_threshold: float = 0.8,
    ):
        self.hourly_limit = hourly_limit
        self.daily_limit = daily_limit
        self.monthly_limit = monthly_limit
        self.alert_threshold = alert_threshold
        
        self._hourly: Optional[BudgetPeriod] = None
        self._daily: Optional[BudgetPeriod] = None
        self._monthly: Optional[BudgetPeriod] = None
        self._project_budgets: Dict[str, BudgetPeriod] = {}
        
        self._init_periods()
    
    def _init_periods(self) -> None:
        """Initialize budget periods"""
        now = datetime.utcnow()
        
        # Hourly
        hour_start = now.replace(minute=0, second=0, microsecond=0)
        self._hourly = BudgetPeriod(
            period_start=hour_start,
            period_end=hour_start + timedelta(hours=1),
            budget_limit=self.hourly_limit,
        )
        
        # Daily
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        self._daily = BudgetPeriod(
            period_start=day_start,
            period_end=day_start + timedelta(days=1),
            budget_limit=self.daily_limit,
        )
        
        # Monthly
        month_start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        if now.month == 12:
            next_month = month_start.replace(year=now.year + 1, month=1)
        else:
            next_month = month_start.replace(month=now.month + 1)
        
        self._monthly = BudgetPeriod(
            period_start=month_start,
            period_end=next_month,
            budget_limit=self.monthly_limit,
        )
    
    def _refresh_periods(self) -> None:
        """Refresh expired periods"""
        if self._hourly and self._hourly.is_expired():
            self._init_periods()
        elif self._daily and self._daily.is_expired():
            self._init_periods()
        elif self._monthly and self._monthly.is_expired():
            self._init_periods()
    
    def check_budget(
        self,
        estimated_cost: float,
        project_id: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Check if request is within budget.
        
        Returns (allowed, reason_if_denied).
        """
        self._refresh_periods()
        
        # Check hourly
        if self._hourly and self._hourly.remaining < estimated_cost:
            return False, f"Hourly budget exhausted (${self._hourly.spent:.2f}/${self._hourly.budget_limit:.2f})"
        
        # Check daily
        if self._daily and self._daily.remaining < estimated_cost:
            return False, f"Daily budget exhausted (${self._daily.spent:.2f}/${self._daily.budget_limit:.2f})"
        
        # Check monthly
        if self._monthly and self._monthly.remaining < estimated_cost:
            return False, f"Monthly budget exhausted (${self._monthly.spent:.2f}/${self._monthly.budget_limit:.2f})"
        
        # Check project budget
        if project_id and project_id in self._project_budgets:
            project = self._project_budgets[project_id]
            if project.remaining < estimated_cost:
                return False, f"Project budget exhausted"
        
        return True, None
    
    def record_usage(
        self,
        cost: float,
        tokens: int,
        project_id: Optional[str] = None,
    ) -> List[str]:
        """
        Record usage and return any alerts.
        """
        self._refresh_periods()
        alerts = []
        
        for period in [self._hourly, self._daily, self._monthly]:
            if period:
                period.spent += cost
                period.tokens_used += tokens
                period.requests += 1
                
                if period.utilization >= self.alert_threshold:
                    alerts.append(
                        f"Budget alert: {period.utilization:.0%} of "
                        f"${period.budget_limit:.2f} used"
                    )
        
        if project_id and project_id in self._project_budgets:
            project = self._project_budgets[project_id]
            project.spent += cost
            project.tokens_used += tokens
            project.requests += 1
        
        return alerts
    
    def set_project_budget(
        self,
        project_id: str,
        budget: float,
        duration_hours: int = 24,
    ) -> None:
        """Set budget for a specific project"""
        now = datetime.utcnow()
        self._project_budgets[project_id] = BudgetPeriod(
            period_start=now,
            period_end=now + timedelta(hours=duration_hours),
            budget_limit=budget,
        )
    
    def get_status(self) -> Dict[str, Any]:
        """Get current budget status"""
        self._refresh_periods()
        
        return {
            "hourly": {
                "spent": self._hourly.spent if self._hourly else 0,
                "limit": self._hourly.budget_limit if self._hourly else 0,
                "remaining": self._hourly.remaining if self._hourly else 0,
                "utilization": f"{self._hourly.utilization:.0%}" if self._hourly else "0%",
            },
            "daily": {
                "spent": self._daily.spent if self._daily else 0,
                "limit": self._daily.budget_limit if self._daily else 0,
                "remaining": self._daily.remaining if self._daily else 0,
                "utilization": f"{self._daily.utilization:.0%}" if self._daily else "0%",
            },
            "monthly": {
                "spent": self._monthly.spent if self._monthly else 0,
                "limit": self._monthly.budget_limit if self._monthly else 0,
                "remaining": self._monthly.remaining if self._monthly else 0,
                "utilization": f"{self._monthly.utilization:.0%}" if self._monthly else "0%",
            },
            "projects": {
                pid: {
                    "spent": p.spent,
                    "limit": p.budget_limit,
                    "remaining": p.remaining,
                }
                for pid, p in self._project_budgets.items()
            },
        }


# =============================================================================
# OPTIMIZATION RESULT
# =============================================================================

@dataclass
class OptimizationResult:
    """Result of cost optimization"""
    original_prompt: str
    optimized_prompt: str
    
    # Compression
    compression_applied: bool = False
    compression_ratio: float = 1.0
    tokens_saved: int = 0
    
    # Routing
    original_model: Optional[str] = None
    recommended_model: str = ""
    model_changed: bool = False
    complexity: Optional[TaskComplexity] = None
    
    # Budget
    estimated_cost: float = 0.0
    budget_allowed: bool = True
    budget_warning: Optional[str] = None
    
    # Overall
    cost_reduction_percent: float = 0.0
    optimization_applied: List[str] = field(default_factory=list)


# =============================================================================
# COST OPTIMIZER
# =============================================================================

class CostConfig(BaseModel):
    """Cost optimization configuration"""
    # Compression
    compression_enabled: bool = True
    aggressive_compression: bool = False
    max_context_tokens: int = 16000
    
    # Routing
    model_routing_enabled: bool = True
    prefer_cheap_models: bool = True
    allow_model_downgrade: bool = True
    
    # Budget
    budget_enabled: bool = True
    hourly_budget: float = 10.0
    daily_budget: float = 100.0
    monthly_budget: float = 1000.0
    alert_threshold: float = 0.8
    
    # Caching (defer to cache module)
    cache_enabled: bool = True


class CostOptimizer:
    """
    Main cost optimization orchestrator.
    
    Combines all techniques:
    - Prompt compression
    - Model routing
    - Token budgeting
    - Caching integration
    """
    
    def __init__(self, config: Optional[CostConfig] = None):
        self.config = config or CostConfig()
        
        self.compressor = PromptCompressor(
            max_context_tokens=self.config.max_context_tokens,
            aggressive=self.config.aggressive_compression,
        )
        
        self.router = ModelRouter(
            prefer_cheap=self.config.prefer_cheap_models,
        )
        
        self.budget = TokenBudget(
            hourly_limit=self.config.hourly_budget,
            daily_limit=self.config.daily_budget,
            monthly_limit=self.config.monthly_budget,
            alert_threshold=self.config.alert_threshold,
        ) if self.config.budget_enabled else None
        
        # Tracking
        self._total_saved = 0.0
        self._optimizations_applied = 0
    
    def optimize(
        self,
        prompt: str,
        task_type: str = "",
        preferred_provider: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> OptimizationResult:
        """
        Apply all cost optimizations to a prompt.
        """
        result = OptimizationResult(
            original_prompt=prompt,
            optimized_prompt=prompt,
            original_model=preferred_provider,
        )
        
        optimizations = []
        
        # 1. Prompt Compression
        if self.config.compression_enabled:
            compression = self.compressor.compress(prompt)
            
            if compression.tokens_saved > 0:
                result.optimized_prompt = compression.compressed
                result.compression_applied = True
                result.compression_ratio = compression.compression_ratio
                result.tokens_saved = compression.tokens_saved
                optimizations.extend(compression.techniques_applied)
        
        # 2. Model Routing
        if self.config.model_routing_enabled:
            recommended, complexity, reason = self.router.recommend_model(
                prompt=result.optimized_prompt,
                task_type=task_type,
                preferred_provider=preferred_provider,
                budget_remaining=self.budget.get_status()["daily"]["remaining"] if self.budget else None,
            )
            
            result.recommended_model = recommended
            result.complexity = complexity
            
            if recommended != preferred_provider:
                result.model_changed = True
                optimizations.append(f"model_routing:{reason}")
        else:
            result.recommended_model = preferred_provider or "claude_sonnet_4.5"
        
        # 3. Estimate Cost
        input_tokens = len(result.optimized_prompt) // 4
        output_tokens = min(input_tokens * 2, 4096)  # Estimate
        
        result.estimated_cost = ModelPricing.get_cost(
            result.recommended_model,
            input_tokens,
            output_tokens,
        )
        
        # 4. Budget Check
        if self.budget:
            allowed, reason = self.budget.check_budget(
                result.estimated_cost,
                project_id,
            )
            result.budget_allowed = allowed
            if not allowed:
                result.budget_warning = reason
        
        # 5. Calculate savings
        if result.original_model:
            original_cost = ModelPricing.get_cost(
                result.original_model,
                len(prompt) // 4,
                output_tokens,
            )
            if original_cost > 0:
                result.cost_reduction_percent = (
                    (original_cost - result.estimated_cost) / original_cost
                ) * 100
        
        result.optimization_applied = optimizations
        
        if optimizations:
            self._optimizations_applied += 1
            self._total_saved += max(0, result.cost_reduction_percent / 100 * result.estimated_cost)
        
        return result
    
    def record_completion(
        self,
        cost: float,
        tokens: int,
        project_id: Optional[str] = None,
    ) -> List[str]:
        """Record completed request and return any budget alerts"""
        if self.budget:
            return self.budget.record_usage(cost, tokens, project_id)
        return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get optimization statistics"""
        return {
            "optimizations_applied": self._optimizations_applied,
            "estimated_savings": f"${self._total_saved:.4f}",
            "budget": self.budget.get_status() if self.budget else None,
            "config": {
                "compression": self.config.compression_enabled,
                "routing": self.config.model_routing_enabled,
                "budget": self.config.budget_enabled,
            },
        }


# Global optimizer instance
_optimizer: Optional[CostOptimizer] = None


def get_optimizer(config: Optional[CostConfig] = None) -> CostOptimizer:
    """Get global optimizer instance"""
    global _optimizer
    if _optimizer is None:
        _optimizer = CostOptimizer(config)
    return _optimizer
