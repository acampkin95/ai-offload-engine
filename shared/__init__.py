"""
Shared Package for AI Offload Engine v0.2
==========================================
Protocol definitions, models, validators, caching, and cost optimization.
"""

from shared.models import (
    # Enums
    TaskType,
    TaskPriority,
    TaskStatus,
    AgentProvider,
    AgentRole,
    TeamType,
    ErrorSeverity,
    QualityGateType,
    QualityGateStatus,
    EngineCommand,
    EngineEvent,
    
    # Error Handling
    OffloadError,
    OffloadException,
    ErrorCatalog,
    
    # Quality Gates
    PromptValidationConfig,
    TokenLimitConfig,
    RateLimitConfig,
    ContentSafetyConfig,
    QualityGate,
    QualityGateResult,
    QualityGateChain,
    
    # Core Models
    TaskContext,
    ExternalPromptRequest,
    TaskRequest,
    TaskResult,
    AgentMessage,
    ReviewResult,
    
    # Team Models
    AgentConfig,
    TeamConfig,
    
    # Protocol
    ProtocolMessage,
)

from shared.validators import (
    QualityGateValidator,
    ValidationResult,
    GateRegistry,
    PatternMatcher,
    get_validator,
)

from shared.cache import (
    CacheEntry,
    CacheConfig,
    CacheStats,
    PromptCache,
    InMemoryCache,
    FileCache,
    SemanticCache,
    TieredCache,
    get_cache,
)

from shared.cost_optimizer import (
    CostOptimizer,
    CostConfig,
    PromptCompressor,
    ModelRouter,
    TokenBudget,
    OptimizationResult,
    ModelPricing,
    TaskComplexity,
    CompressionResult,
    get_optimizer,
)

from shared.prompt_processor import (
    PromptProcessor,
    ProcessorConfig,
    PromptEnhancer,
    ContextPruner,
    TemplateEngine,
    QualityScorer,
    ProcessingResult,
    PromptTemplates,
    PromptQuality,
    QualityScore,
    get_processor,
)

__version__ = "0.2.0"

__all__ = [
    # Version
    "__version__",
    
    # Enums
    "TaskType",
    "TaskPriority",
    "TaskStatus",
    "AgentProvider",
    "AgentRole",
    "TeamType",
    "ErrorSeverity",
    "QualityGateType",
    "QualityGateStatus",
    "EngineCommand",
    "EngineEvent",
    "TaskComplexity",
    "PromptQuality",
    
    # Error Handling
    "OffloadError",
    "OffloadException",
    "ErrorCatalog",
    
    # Quality Gates
    "PromptValidationConfig",
    "TokenLimitConfig",
    "RateLimitConfig",
    "ContentSafetyConfig",
    "QualityGate",
    "QualityGateResult",
    "QualityGateChain",
    
    # Validators
    "QualityGateValidator",
    "ValidationResult",
    "GateRegistry",
    "PatternMatcher",
    "get_validator",
    
    # Cache
    "CacheEntry",
    "CacheConfig",
    "CacheStats",
    "PromptCache",
    "InMemoryCache",
    "FileCache",
    "SemanticCache",
    "TieredCache",
    "get_cache",
    
    # Cost Optimizer
    "CostOptimizer",
    "CostConfig",
    "PromptCompressor",
    "ModelRouter",
    "TokenBudget",
    "OptimizationResult",
    "ModelPricing",
    "CompressionResult",
    "get_optimizer",
    
    # Prompt Processor
    "PromptProcessor",
    "ProcessorConfig",
    "PromptEnhancer",
    "ContextPruner",
    "TemplateEngine",
    "QualityScorer",
    "ProcessingResult",
    "PromptTemplates",
    "QualityScore",
    "get_processor",
    
    # Core Models
    "TaskContext",
    "ExternalPromptRequest",
    "TaskRequest",
    "TaskResult",
    "AgentMessage",
    "ReviewResult",
    
    # Team Models
    "AgentConfig",
    "TeamConfig",
    
    # Protocol
    "ProtocolMessage",
]
