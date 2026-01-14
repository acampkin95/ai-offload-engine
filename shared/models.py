"""
Shared Models for AI Offload Engine v0.2
=========================================
Protocol definitions with enhanced error handling and quality gates
for externally bound API prompts.
"""

from enum import Enum
from typing import Optional, List, Dict, Any, Union
from datetime import datetime
from pydantic import BaseModel, Field, field_validator, model_validator
import uuid
import re


# =============================================================================
# ENUMS
# =============================================================================

class TaskType(str, Enum):
    """Types of tasks that can be offloaded"""
    # Singular Tasks
    SINGLE_CODE = "single_code"
    COMPLEX_PLANNING = "complex_planning"
    QUICK_LOOKUP = "quick_lookup"
    ONE_SHOT_SEARCH = "one_shot_search"
    DEEP_RESEARCH = "deep_research"
    
    # Team/Collaborative Tasks
    CODE_REVIEW = "code_review"
    PARALLEL_RESEARCH = "parallel_research"
    COMPLEX_REASONING = "complex_reasoning"
    PROJECT_OFFLOAD = "project_offload"


class TaskPriority(str, Enum):
    """Priority levels for task scheduling"""
    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"
    LOW = "low"
    BATCH = "batch"


class TaskStatus(str, Enum):
    """Task lifecycle status"""
    PENDING = "pending"
    QUEUED = "queued"
    VALIDATING = "validating"
    DISPATCHED = "dispatched"
    IN_PROGRESS = "in_progress"
    REVIEWING = "reviewing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class AgentProvider(str, Enum):
    """Available agent providers"""
    CLAUDE_OPUS = "claude_opus_4.5"
    CLAUDE_SONNET = "claude_sonnet_4.5"
    DEEPINFRA_QWEN3 = "deepinfra_qwen3"
    DEEPINFRA_LLAMA = "deepinfra_llama"
    PERPLEXITY_SONAR = "perplexity_sonar"
    PERPLEXITY_DEEP = "perplexity_deep_research"


class AgentRole(str, Enum):
    """Specialist agent roles for team composition"""
    PROJECT_MANAGER = "project_manager"
    TECH_LEAD = "tech_lead"
    ARCHITECT = "architect"
    SENIOR_ENGINEER = "senior_engineer"
    BACKEND_SPECIALIST = "backend_specialist"
    FRONTEND_SPECIALIST = "frontend_specialist"
    DEVOPS_ENGINEER = "devops_engineer"
    QC_LEAD = "qc_lead"
    CODE_REVIEWER = "code_reviewer"
    SECURITY_ANALYST = "security_analyst"
    RESEARCH_LEAD = "research_lead"
    DOCUMENTATION_SPECIALIST = "documentation_specialist"


class TeamType(str, Enum):
    """Pre-configured team compositions"""
    CODE_REVIEW_TEAM = "code_review"
    RESEARCH_SYNTHESIS = "research_synthesis"
    PROJECT_DEVELOPMENT = "project_development"
    ARCHITECTURE_REVIEW = "architecture_review"


class ErrorSeverity(str, Enum):
    """Error severity levels"""
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"
    FATAL = "fatal"


class QualityGateType(str, Enum):
    """Types of quality gates"""
    PROMPT_VALIDATION = "prompt_validation"
    INPUT_SANITIZATION = "input_sanitization"
    CONTENT_SAFETY = "content_safety"
    RATE_LIMIT = "rate_limit"
    TOKEN_LIMIT = "token_limit"
    CONTEXT_VALIDATION = "context_validation"
    OUTPUT_VALIDATION = "output_validation"
    SECURITY_SCAN = "security_scan"


class QualityGateStatus(str, Enum):
    """Status of a quality gate check"""
    PENDING = "pending"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"
    WARNING = "warning"


# =============================================================================
# ERROR HANDLING MODELS
# =============================================================================

class OffloadError(BaseModel):
    """Structured error for the offload system"""
    error_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:12])
    code: str
    message: str
    severity: ErrorSeverity = ErrorSeverity.ERROR
    details: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    recoverable: bool = True
    retry_after_seconds: Optional[int] = None
    
    # Context
    task_id: Optional[str] = None
    provider: Optional[AgentProvider] = None
    gate_id: Optional[str] = None
    
    def to_exception(self) -> Exception:
        """Convert to a Python exception"""
        return OffloadException(self)


class OffloadException(Exception):
    """Exception wrapper for OffloadError"""
    
    def __init__(self, error: OffloadError):
        self.error = error
        super().__init__(f"[{error.code}] {error.message}")


class ErrorCatalog:
    """Predefined error codes and messages"""
    
    # Validation Errors (1xxx)
    PROMPT_EMPTY = ("E1001", "Prompt cannot be empty")
    PROMPT_TOO_LONG = ("E1002", "Prompt exceeds maximum length")
    PROMPT_INVALID_CHARS = ("E1003", "Prompt contains invalid characters")
    PROMPT_INJECTION_DETECTED = ("E1004", "Potential prompt injection detected")
    CONTEXT_INVALID = ("E1005", "Invalid task context provided")
    
    # API Errors (2xxx)
    API_CONNECTION_FAILED = ("E2001", "Failed to connect to API provider")
    API_AUTHENTICATION_FAILED = ("E2002", "API authentication failed")
    API_RATE_LIMITED = ("E2003", "API rate limit exceeded")
    API_TIMEOUT = ("E2004", "API request timed out")
    API_RESPONSE_INVALID = ("E2005", "Invalid response from API provider")
    API_QUOTA_EXCEEDED = ("E2006", "API quota exceeded")
    
    # Quality Gate Errors (3xxx)
    GATE_VALIDATION_FAILED = ("E3001", "Quality gate validation failed")
    GATE_TIMEOUT = ("E3002", "Quality gate check timed out")
    GATE_SAFETY_BLOCK = ("E3003", "Content blocked by safety gate")
    GATE_TOKEN_LIMIT = ("E3004", "Token limit exceeded")
    
    # Engine Errors (4xxx)
    ENGINE_UNAVAILABLE = ("E4001", "Remote engine unavailable")
    ENGINE_OVERLOADED = ("E4002", "Engine is overloaded")
    TEAM_CREATION_FAILED = ("E4003", "Failed to create agent team")
    TASK_EXECUTION_FAILED = ("E4004", "Task execution failed")
    
    # Internal Errors (5xxx)
    INTERNAL_ERROR = ("E5001", "Internal system error")
    SERIALIZATION_ERROR = ("E5002", "Message serialization failed")
    
    @classmethod
    def create_error(
        cls,
        error_def: tuple,
        severity: ErrorSeverity = ErrorSeverity.ERROR,
        details: Optional[Dict[str, Any]] = None,
        **kwargs
    ) -> OffloadError:
        """Create an OffloadError from a catalog entry"""
        code, message = error_def
        return OffloadError(
            code=code,
            message=message,
            severity=severity,
            details=details,
            **kwargs
        )


# =============================================================================
# QUALITY GATE MODELS
# =============================================================================

class PromptValidationConfig(BaseModel):
    """Configuration for prompt validation quality gate"""
    min_length: int = 3
    max_length: int = 100000
    max_tokens: int = 128000
    
    # Pattern detection
    block_injection_patterns: bool = True
    block_jailbreak_attempts: bool = True
    block_system_prompts: bool = True
    
    # Content policies
    require_task_clarity: bool = True
    block_harmful_content: bool = True
    
    # Custom patterns to block (regex)
    blocked_patterns: List[str] = Field(default_factory=list)
    
    # Custom patterns to require (at least one must match)
    required_patterns: List[str] = Field(default_factory=list)


class TokenLimitConfig(BaseModel):
    """Configuration for token limit quality gate"""
    max_input_tokens: int = 128000
    max_output_tokens: int = 16384
    max_context_tokens: int = 200000
    warn_at_percentage: float = 0.8


class RateLimitConfig(BaseModel):
    """Configuration for rate limiting quality gate"""
    requests_per_minute: int = 60
    requests_per_hour: int = 1000
    requests_per_day: int = 10000
    burst_limit: int = 10
    cooldown_seconds: int = 60


class ContentSafetyConfig(BaseModel):
    """Configuration for content safety quality gate"""
    block_pii: bool = True
    block_secrets: bool = True
    block_code_injection: bool = True
    block_sql_injection: bool = True
    block_xss: bool = True
    
    # API key patterns to detect
    secret_patterns: List[str] = Field(default_factory=lambda: [
        r"sk-[a-zA-Z0-9]{20,}",  # OpenAI/Anthropic style
        r"[a-zA-Z0-9]{32,}",     # Generic long tokens
        r"-----BEGIN.*PRIVATE KEY-----",  # Private keys
        r"password\s*[=:]\s*['\"]?[^'\"\s]+",  # Password assignments
    ])
    
    # PII patterns
    pii_patterns: List[str] = Field(default_factory=lambda: [
        r"\b\d{3}-\d{2}-\d{4}\b",  # SSN
        r"\b\d{16}\b",             # Credit card
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",  # Email
    ])


class QualityGateResult(BaseModel):
    """Result of a quality gate check"""
    gate_id: str
    gate_type: QualityGateType
    status: QualityGateStatus
    message: Optional[str] = None
    score: float = Field(default=1.0, ge=0.0, le=1.0)
    
    # Detailed findings
    findings: List[Dict[str, Any]] = Field(default_factory=list)
    
    # Timing
    started_at: datetime = Field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    
    # Error if failed
    error: Optional[OffloadError] = None


class QualityGate(BaseModel):
    """Quality gate definition for task validation"""
    gate_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str
    gate_type: QualityGateType
    
    # Gate configuration
    enabled: bool = True
    blocking: bool = True  # If True, failure stops processing
    required_score: float = Field(default=0.8, ge=0.0, le=1.0)
    
    # Retry behavior
    auto_retry: bool = True
    max_retries: int = 2
    retry_delay_seconds: int = 5
    
    # Custom criteria (for manual gates)
    criteria: List[str] = Field(default_factory=list)
    
    # Type-specific configurations
    prompt_config: Optional[PromptValidationConfig] = None
    token_config: Optional[TokenLimitConfig] = None
    rate_config: Optional[RateLimitConfig] = None
    safety_config: Optional[ContentSafetyConfig] = None


class QualityGateChain(BaseModel):
    """Chain of quality gates to apply to a request"""
    chain_id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    name: str = "default"
    gates: List[QualityGate] = Field(default_factory=list)
    
    # Chain behavior
    fail_fast: bool = True  # Stop on first blocking failure
    require_all_pass: bool = True
    minimum_gates_passed: int = 0
    
    @classmethod
    def default_external_api_chain(cls) -> "QualityGateChain":
        """Create default gate chain for external API prompts"""
        return cls(
            name="external_api_default",
            gates=[
                QualityGate(
                    name="Prompt Validation",
                    gate_type=QualityGateType.PROMPT_VALIDATION,
                    prompt_config=PromptValidationConfig(),
                    blocking=True,
                ),
                QualityGate(
                    name="Content Safety",
                    gate_type=QualityGateType.CONTENT_SAFETY,
                    safety_config=ContentSafetyConfig(),
                    blocking=True,
                ),
                QualityGate(
                    name="Token Limit",
                    gate_type=QualityGateType.TOKEN_LIMIT,
                    token_config=TokenLimitConfig(),
                    blocking=True,
                ),
                QualityGate(
                    name="Input Sanitization",
                    gate_type=QualityGateType.INPUT_SANITIZATION,
                    blocking=False,
                    required_score=0.7,
                ),
            ]
        )


# =============================================================================
# CORE MODELS
# =============================================================================

class TaskContext(BaseModel):
    """Context information for task execution"""
    project_path: Optional[str] = None
    working_directory: Optional[str] = None
    language: Optional[str] = None
    framework: Optional[str] = None
    relevant_files: List[str] = Field(default_factory=list)
    code_snippets: Dict[str, str] = Field(default_factory=dict)
    dependencies: List[str] = Field(default_factory=list)
    environment: Dict[str, str] = Field(default_factory=dict)
    max_context_tokens: int = 16000
    
    @field_validator("working_directory", "project_path")
    @classmethod
    def validate_paths(cls, v: Optional[str]) -> Optional[str]:
        """Validate and sanitize paths"""
        if v is None:
            return None
        # Block path traversal attempts
        if ".." in v or v.startswith("/etc") or v.startswith("/root"):
            raise ValueError("Invalid path: potential path traversal detected")
        return v


class ExternalPromptRequest(BaseModel):
    """
    Request wrapper for externally bound API prompts with validation.
    Use this for prompts coming from external sources (webhooks, APIs, etc.)
    """
    prompt: str
    source: str = "external"
    source_ip: Optional[str] = None
    api_key_id: Optional[str] = None
    
    # Metadata
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Override quality gates
    quality_gate_chain: Optional[str] = "external_api_default"
    skip_gates: List[str] = Field(default_factory=list)
    
    # Rate limiting context
    client_id: Optional[str] = None
    organization_id: Optional[str] = None
    
    @field_validator("prompt")
    @classmethod
    def validate_prompt_basic(cls, v: str) -> str:
        """Basic prompt validation"""
        if not v or not v.strip():
            raise ValueError("Prompt cannot be empty")
        if len(v) > 500000:  # 500KB limit
            raise ValueError("Prompt exceeds maximum size")
        return v.strip()
    
    @field_validator("source_ip")
    @classmethod  
    def validate_ip(cls, v: Optional[str]) -> Optional[str]:
        """Validate IP address format"""
        if v is None:
            return None
        # Basic IP validation
        import re
        ipv4_pattern = r"^(\d{1,3}\.){3}\d{1,3}$"
        ipv6_pattern = r"^([0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}$"
        if not (re.match(ipv4_pattern, v) or re.match(ipv6_pattern, v)):
            raise ValueError("Invalid IP address format")
        return v


class TaskRequest(BaseModel):
    """Request to offload a task to the remote engine"""
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_type: TaskType
    priority: TaskPriority = TaskPriority.NORMAL
    
    # Task content
    prompt: str
    context: Optional[TaskContext] = None
    
    # External prompt wrapper (for API-bound prompts)
    external_request: Optional[ExternalPromptRequest] = None
    
    # Execution preferences
    preferred_provider: Optional[AgentProvider] = None
    require_team: bool = False
    team_type: Optional[TeamType] = None
    team_size: int = Field(default=5, ge=1, le=12)
    
    # Quality gates
    quality_gate_chain: Optional[str] = None
    quality_gates: List[QualityGate] = Field(default_factory=list)
    gate_results: List[QualityGateResult] = Field(default_factory=list)
    require_review: bool = False
    
    # Error handling
    max_retries: int = 3
    retry_on_errors: List[str] = Field(default_factory=lambda: [
        "E2003",  # Rate limited
        "E2004",  # Timeout
        "E4002",  # Engine overloaded
    ])
    fallback_providers: List[AgentProvider] = Field(default_factory=list)
    
    # Metadata
    created_at: datetime = Field(default_factory=datetime.utcnow)
    timeout_seconds: int = 300
    callback_url: Optional[str] = None
    
    # IDE integration
    windsurf_session_id: Optional[str] = None
    vscode_workspace: Optional[str] = None
    
    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, v: str) -> str:
        """Validate prompt is not empty"""
        if not v or not v.strip():
            raise ValueError("Prompt cannot be empty")
        return v.strip()
    
    @model_validator(mode="after")
    def set_external_chain(self) -> "TaskRequest":
        """Auto-set quality gate chain for external requests"""
        if self.external_request and not self.quality_gate_chain:
            self.quality_gate_chain = "external_api_default"
        return self


class AgentMessage(BaseModel):
    """Message from/to an agent"""
    agent_id: str
    role: AgentRole
    content: str
    reasoning: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    
    # Error tracking
    error: Optional[OffloadError] = None


class ReviewResult(BaseModel):
    """Result of a code review or QC check"""
    reviewer_id: str
    reviewer_role: AgentRole
    approved: bool
    score: float = Field(ge=0.0, le=1.0)
    issues: List[str] = Field(default_factory=list)
    suggestions: List[str] = Field(default_factory=list)
    comments: str = ""
    
    # Quality gate results for this review
    gate_results: List[QualityGateResult] = Field(default_factory=list)


class TaskResult(BaseModel):
    """Result returned from task execution"""
    task_id: str
    status: TaskStatus
    
    # Primary output
    result: Optional[str] = None
    artifacts: Dict[str, Any] = Field(default_factory=dict)
    
    # Execution details
    agents_used: List[str] = Field(default_factory=list)
    provider_used: Optional[AgentProvider] = None
    team_id: Optional[str] = None
    
    # Quality & Review
    reviews: List[ReviewResult] = Field(default_factory=list)
    quality_scores: Dict[str, float] = Field(default_factory=dict)
    gate_results: List[QualityGateResult] = Field(default_factory=list)
    
    # Conversation/reasoning chain
    agent_messages: List[AgentMessage] = Field(default_factory=list)
    
    # Error handling
    errors: List[OffloadError] = Field(default_factory=list)
    error: Optional[str] = None  # Legacy field
    retry_count: int = 0
    fallback_used: bool = False
    
    # Metrics
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    total_tokens: int = 0
    estimated_cost: float = 0.0
    
    def add_error(self, error: OffloadError) -> None:
        """Add an error to the result"""
        self.errors.append(error)
        if not self.error:
            self.error = error.message
    
    def has_critical_errors(self) -> bool:
        """Check if there are any critical/fatal errors"""
        return any(e.severity in [ErrorSeverity.CRITICAL, ErrorSeverity.FATAL] 
                   for e in self.errors)
    
    def get_gate_status(self) -> Dict[str, QualityGateStatus]:
        """Get status of all quality gates"""
        return {gr.gate_id: gr.status for gr in self.gate_results}


# =============================================================================
# TEAM MODELS
# =============================================================================

class AgentConfig(BaseModel):
    """Configuration for an individual agent"""
    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    role: AgentRole
    provider: AgentProvider
    model_override: Optional[str] = None
    system_prompt: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 4096
    
    # Error handling for this agent
    max_retries: int = 2
    timeout_seconds: int = 120


class TeamConfig(BaseModel):
    """Configuration for a team of agents"""
    team_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    team_type: TeamType
    name: str
    agents: List[AgentConfig] = Field(default_factory=list)
    max_agents: int = 12
    consensus_threshold: float = 0.7
    debate_rounds: int = 2
    
    # Quality gates for team output
    output_gates: List[QualityGate] = Field(default_factory=list)


# =============================================================================
# PROTOCOL MESSAGES
# =============================================================================

class EngineCommand(str, Enum):
    """Commands from host to engine"""
    SUBMIT_TASK = "submit_task"
    CANCEL_TASK = "cancel_task"
    GET_STATUS = "get_status"
    SPIN_UP_TEAM = "spin_up_team"
    DISSOLVE_TEAM = "dissolve_team"
    VALIDATE_PROMPT = "validate_prompt"
    PING = "ping"
    SHUTDOWN = "shutdown"


class EngineEvent(str, Enum):
    """Events from engine to host"""
    TASK_QUEUED = "task_queued"
    TASK_VALIDATED = "task_validated"
    TASK_STARTED = "task_started"
    TASK_PROGRESS = "task_progress"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TASK_REJECTED = "task_rejected"
    GATE_PASSED = "gate_passed"
    GATE_FAILED = "gate_failed"
    TEAM_READY = "team_ready"
    AGENT_MESSAGE = "agent_message"
    HEARTBEAT = "heartbeat"
    ERROR = "error"


class ProtocolMessage(BaseModel):
    """Wire protocol message"""
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    version: str = "0.2.0"
    
    # Command or event
    command: Optional[EngineCommand] = None
    event: Optional[EngineEvent] = None
    
    # Payload
    task_request: Optional[TaskRequest] = None
    task_result: Optional[TaskResult] = None
    team_config: Optional[TeamConfig] = None
    external_prompt: Optional[ExternalPromptRequest] = None
    
    # Quality gate
    gate_result: Optional[QualityGateResult] = None
    
    # Error
    error: Optional[OffloadError] = None
    
    # Progress/status
    task_id: Optional[str] = None
    progress: Optional[float] = None
    status_message: Optional[str] = None
    
    # Metadata
    correlation_id: Optional[str] = None
