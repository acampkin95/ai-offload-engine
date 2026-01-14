"""
Task Executor v0.2
==================
Executes individual tasks with:
- Quality gate validation
- Prompt caching
- Cost optimization
- Prompt pre-processing
- Error handling with retry
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any, Dict, Optional, Set

import sys
from pathlib import Path
_project_root = Path(__file__).parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from shared.models import (
    AgentProvider,
    AgentRole,
    ErrorCatalog,
    ErrorSeverity,
    OffloadError,
    QualityGateResult,
    QualityGateStatus,
    TaskRequest,
    TaskResult,
    TaskStatus,
    TaskType,
    TeamType,
)
from shared.validators import get_validator, ValidationResult
from shared.cache import get_cache, CacheConfig, PromptCache
from shared.cost_optimizer import get_optimizer, CostConfig, CostOptimizer
from shared.prompt_processor import get_processor, ProcessorConfig, PromptProcessor
from remote_engine.src.agents.pool_manager import AgentPoolManager, Agent
from remote_engine.src.orchestration.team_orchestrator import TeamOrchestrator

__all__ = ["TaskExecutor"]

logger = logging.getLogger(__name__)


class TaskExecutor:
    """
    Executes tasks with full optimization pipeline.
    
    v0.2 Features:
    - Quality gate validation for external API prompts
    - Prompt/response caching with tiered storage
    - Cost optimization (compression, routing, budgeting)
    - Prompt pre-processing (enhancement, templates)
    - Structured error handling with retry logic
    - Fallback provider support
    """
    
    # Task type to provider mapping
    TASK_ROUTING: Dict[TaskType, AgentProvider] = {
        TaskType.SINGLE_CODE: AgentProvider.CLAUDE_OPUS,
        TaskType.COMPLEX_PLANNING: AgentProvider.CLAUDE_SONNET,
        TaskType.QUICK_LOOKUP: AgentProvider.PERPLEXITY_SONAR,
        TaskType.ONE_SHOT_SEARCH: AgentProvider.PERPLEXITY_SONAR,
        TaskType.DEEP_RESEARCH: AgentProvider.PERPLEXITY_DEEP,
    }
    
    # Task type to role mapping
    ROLE_ROUTING: Dict[TaskType, AgentRole] = {
        TaskType.SINGLE_CODE: AgentRole.SENIOR_ENGINEER,
        TaskType.COMPLEX_PLANNING: AgentRole.PROJECT_MANAGER,
        TaskType.QUICK_LOOKUP: AgentRole.RESEARCH_LEAD,
        TaskType.ONE_SHOT_SEARCH: AgentRole.RESEARCH_LEAD,
        TaskType.DEEP_RESEARCH: AgentRole.RESEARCH_LEAD,
    }
    
    def __init__(
        self,
        pool_manager: AgentPoolManager,
        team_orchestrator: TeamOrchestrator,
        cache_config: Optional[CacheConfig] = None,
        cost_config: Optional[CostConfig] = None,
        processor_config: Optional[ProcessorConfig] = None,
    ) -> None:
        self.pool_manager = pool_manager
        self.team_orchestrator = team_orchestrator
        
        # Initialize components
        self.validator = get_validator()
        self.cache = get_cache(cache_config)
        self.optimizer = get_optimizer(cost_config)
        self.processor = get_processor(processor_config)
        
        self.active_tasks: Set[str] = set()
        self._cancelled_tasks: Set[str] = set()
        
        # Metrics
        self._tasks_executed = 0
        self._tasks_failed = 0
        self._tasks_rejected = 0
        self._cache_hits = 0
        self._cost_savings = 0.0
    
    async def execute(self, request: TaskRequest) -> TaskResult:
        """
        Execute a task request with full optimization pipeline.
        
        Pipeline:
        1. Check cache for existing response
        2. Validate through quality gates
        3. Pre-process prompt (enhance, compress)
        4. Optimize cost (model routing, budgeting)
        5. Execute with retry/fallback
        6. Cache response
        7. Return result with metrics
        """
        self.active_tasks.add(request.task_id)
        started_at = datetime.utcnow()
        
        result = TaskResult(
            task_id=request.task_id,
            status=TaskStatus.PENDING,
            started_at=started_at,
        )
        
        try:
            # Check cancellation
            if request.task_id in self._cancelled_tasks:
                return self._cancelled_result(request, started_at)
            
            # Determine provider
            provider = request.preferred_provider or self.TASK_ROUTING.get(
                request.task_type, AgentProvider.CLAUDE_SONNET
            )
            
            # 1. Check cache
            cached = await self.cache.get(
                prompt=request.prompt,
                provider=provider.value if hasattr(provider, 'value') else str(provider),
                model=provider.value if hasattr(provider, 'value') else str(provider),
            )
            
            if cached:
                self._cache_hits += 1
                logger.info(f"Cache hit for task {request.task_id}")
                result.status = TaskStatus.COMPLETED
                result.result = cached.response
                result.completed_at = datetime.utcnow()
                result.provider_used = provider
                result.artifacts["cached"] = True
                result.artifacts["cache_savings"] = {
                    "tokens": cached.input_tokens + cached.output_tokens,
                    "cost": cached.estimated_cost,
                }
                return result
            
            # 2. Quality gate validation
            result.status = TaskStatus.VALIDATING
            validation = await self._validate_request(request)
            result.gate_results = validation.results
            
            if not validation.passed:
                result.status = TaskStatus.REJECTED
                result.errors = validation.errors
                result.error = validation.errors[0].message if validation.errors else "Validation failed"
                self._tasks_rejected += 1
                logger.warning(f"Task {request.task_id} rejected: {result.error}")
                return result
            
            # Use sanitized prompt if available
            prompt = validation.sanitized_prompt or request.prompt
            
            # 3. Pre-process prompt
            processing = self.processor.process(
                prompt=prompt,
                context=self._build_context_string(request),
                task_type=request.task_type.value,
            )
            prompt = processing.processed
            
            if processing.quality_score:
                result.quality_scores["prompt_quality"] = processing.quality_score.overall
                result.artifacts["prompt_enhancements"] = processing.enhancements_applied
            
            # 4. Cost optimization
            optimization = self.optimizer.optimize(
                prompt=prompt,
                task_type=request.task_type.value,
                preferred_provider=provider.value if hasattr(provider, 'value') else str(provider),
            )
            
            prompt = optimization.optimized_prompt
            
            # Check budget
            if not optimization.budget_allowed:
                result.status = TaskStatus.REJECTED
                result.error = optimization.budget_warning
                result.add_error(ErrorCatalog.create_error(
                    ErrorCatalog.API_QUOTA_EXCEEDED,
                    details={"reason": optimization.budget_warning},
                ))
                self._tasks_rejected += 1
                return result
            
            # Use recommended model if routing enabled
            if optimization.model_changed:
                # Map string back to provider enum
                provider_map = {
                    "claude_opus_4.5": AgentProvider.CLAUDE_OPUS,
                    "claude_sonnet_4.5": AgentProvider.CLAUDE_SONNET,
                    "deepinfra_qwen3": AgentProvider.DEEPINFRA_QWEN3,
                    "deepinfra_llama": AgentProvider.DEEPINFRA_LLAMA,
                    "perplexity_sonar": AgentProvider.PERPLEXITY_SONAR,
                    "perplexity_deep": AgentProvider.PERPLEXITY_DEEP,
                }
                new_provider = provider_map.get(optimization.recommended_model)
                if new_provider:
                    provider = new_provider
                    result.artifacts["model_routed"] = True
                    result.artifacts["original_model"] = request.preferred_provider
            
            result.artifacts["cost_optimization"] = {
                "compression_ratio": optimization.compression_ratio,
                "tokens_saved": optimization.tokens_saved,
                "cost_reduction": f"{optimization.cost_reduction_percent:.1f}%",
            }
            
            # 5. Execute with retry logic
            # Update request with optimized prompt for execution
            optimized_request = TaskRequest(
                task_id=request.task_id,
                task_type=request.task_type,
                priority=request.priority,
                prompt=prompt,
                context=request.context,
                preferred_provider=provider,
                require_team=request.require_team,
                team_type=request.team_type,
                team_size=request.team_size,
                max_retries=request.max_retries,
                retry_on_errors=request.retry_on_errors,
                fallback_providers=request.fallback_providers,
                timeout_seconds=request.timeout_seconds,
            )
            
            result = await self._execute_with_retry(optimized_request, result, started_at)
            
            # 6. Cache successful response
            if result.status == TaskStatus.COMPLETED and result.result:
                await self.cache.set(
                    prompt=request.prompt,  # Cache with original prompt
                    response=result.result,
                    provider=provider.value if hasattr(provider, 'value') else str(provider),
                    model=provider.value if hasattr(provider, 'value') else str(provider),
                    task_type=request.task_type.value,
                    input_tokens=result.total_tokens // 2,  # Estimate
                    output_tokens=result.total_tokens // 2,
                    estimated_cost=optimization.estimated_cost,
                )
            
            # Record cost usage
            if result.status == TaskStatus.COMPLETED:
                alerts = self.optimizer.record_completion(
                    cost=optimization.estimated_cost,
                    tokens=result.total_tokens,
                )
                if alerts:
                    result.artifacts["budget_alerts"] = alerts
            
            self._tasks_executed += 1
            self._cost_savings += optimization.cost_reduction_percent / 100 * optimization.estimated_cost
            
            return result
            
        except Exception as e:
            logger.exception(f"Task {request.task_id} failed: {e}")
            result.status = TaskStatus.FAILED
            result.add_error(ErrorCatalog.create_error(
                ErrorCatalog.TASK_EXECUTION_FAILED,
                severity=ErrorSeverity.ERROR,
                details={"exception": str(e)},
                task_id=request.task_id,
            ))
            result.completed_at = datetime.utcnow()
            self._tasks_failed += 1
            return result
            
        finally:
            self.active_tasks.discard(request.task_id)
            self._cancelled_tasks.discard(request.task_id)
    
    async def _validate_request(self, request: TaskRequest) -> ValidationResult:
        """Validate request through quality gates"""
        if not request.external_request and not request.quality_gate_chain:
            return ValidationResult(passed=True)
        
        return await self.validator.validate_request(request)
    
    async def _execute_with_retry(
        self,
        request: TaskRequest,
        result: TaskResult,
        started_at: datetime,
    ) -> TaskResult:
        """Execute with retry logic and fallback support"""
        last_error: Optional[OffloadError] = None
        providers_tried: list = []
        
        providers = [request.preferred_provider] if request.preferred_provider else []
        providers.extend(request.fallback_providers)
        if not providers:
            providers = [self.TASK_ROUTING.get(request.task_type, AgentProvider.CLAUDE_SONNET)]
        
        for attempt in range(request.max_retries + 1):
            for provider in providers:
                if provider in providers_tried and attempt == 0:
                    continue
                
                providers_tried.append(provider)
                
                try:
                    if request.require_team:
                        result = await self._execute_team_task(request, started_at, provider)
                    else:
                        result = await self._execute_singular_task(request, started_at, provider)
                    
                    if result.status == TaskStatus.COMPLETED:
                        result.retry_count = attempt
                        result.fallback_used = provider != providers[0]
                        return result
                    
                except Exception as e:
                    error = self._classify_error(e, request.task_id, provider)
                    last_error = error
                    result.add_error(error)
                    
                    if error.code not in request.retry_on_errors:
                        logger.warning(f"Non-retryable error: {error.code}")
                        break
                    
                    if error.retry_after_seconds:
                        await asyncio.sleep(error.retry_after_seconds)
                    elif attempt < request.max_retries:
                        await asyncio.sleep(2 ** attempt)
        
        result.status = TaskStatus.FAILED
        if last_error:
            result.error = last_error.message
        result.completed_at = datetime.utcnow()
        
        return result
    
    async def _execute_singular_task(
        self,
        request: TaskRequest,
        started_at: datetime,
        provider: Optional[AgentProvider] = None,
    ) -> TaskResult:
        """Execute task with single agent"""
        provider = provider or self.TASK_ROUTING.get(
            request.task_type,
            AgentProvider.CLAUDE_SONNET
        )
        role = self.ROLE_ROUTING.get(request.task_type, AgentRole.SENIOR_ENGINEER)
        
        agent = await self.pool_manager.get_idle_agent(provider)
        if not agent:
            agent = await self.pool_manager.create_agent(role=role, provider=provider)
        
        context = self._build_context_string(request)
        
        api_result = await self.pool_manager.execute_agent_task(
            agent=agent,
            task_prompt=request.prompt,
            context=context,
            max_tokens=8192,
        )
        
        return TaskResult(
            task_id=request.task_id,
            status=TaskStatus.COMPLETED,
            result=api_result["content"],
            provider_used=provider,
            agents_used=[agent.agent_id],
            total_tokens=api_result.get("tokens", 0),
            started_at=started_at,
            completed_at=datetime.utcnow(),
        )
    
    async def _execute_team_task(
        self,
        request: TaskRequest,
        started_at: datetime,
        provider: Optional[AgentProvider] = None,
    ) -> TaskResult:
        """Execute task with agent team"""
        from shared.models import TeamConfig
        
        team_type = request.team_type or TeamType.PROJECT_DEVELOPMENT
        team_config = TeamConfig(
            team_type=team_type,
            name=f"Team-{request.task_id[:8]}",
            max_agents=request.team_size,
            debate_rounds=2,
        )
        
        config = await self.team_orchestrator.create_team(team_config)
        team_id = config.team_id
        
        try:
            context = self._build_context_string(request)
            
            if request.task_type == TaskType.CODE_REVIEW:
                team_result = await self.team_orchestrator.execute_code_review(
                    team_id=team_id,
                    code=request.prompt,
                    context=context,
                )
            else:
                team_result = await self.team_orchestrator.execute_team_task(
                    team_id=team_id,
                    task_prompt=request.prompt,
                    context=context,
                    debate_rounds=config.debate_rounds,
                )
            
            result_text = team_result.get("synthesis", str(team_result))
            
            return TaskResult(
                task_id=request.task_id,
                status=TaskStatus.COMPLETED,
                result=result_text,
                team_id=team_id,
                agents_used=[
                    a.agent_id 
                    for a in self.team_orchestrator.teams.get(team_id, type("", (), {"agents": []})()).agents
                ],
                artifacts={"team_result": team_result},
                started_at=started_at,
                completed_at=datetime.utcnow(),
            )
            
        finally:
            await self.team_orchestrator.dissolve_team(team_id)
    
    def _build_context_string(self, request: TaskRequest) -> Optional[str]:
        """Build context string from request"""
        if not request.context:
            return None
        
        parts = []
        if request.context.working_directory:
            parts.append(f"Working Directory: {request.context.working_directory}")
        if request.context.language:
            parts.append(f"Language: {request.context.language}")
        if request.context.framework:
            parts.append(f"Framework: {request.context.framework}")
        if request.context.code_snippets:
            for name, code in request.context.code_snippets.items():
                parts.append(f"\n{name}:\n```\n{code}\n```")
        
        return "\n".join(parts) if parts else None
    
    def _classify_error(
        self,
        exception: Exception,
        task_id: str,
        provider: AgentProvider,
    ) -> OffloadError:
        """Classify exception into structured error"""
        error_str = str(exception).lower()
        
        if "rate limit" in error_str or "429" in error_str:
            return ErrorCatalog.create_error(
                ErrorCatalog.API_RATE_LIMITED,
                task_id=task_id,
                provider=provider,
                recoverable=True,
                retry_after_seconds=60,
            )
        elif "timeout" in error_str or "timed out" in error_str:
            return ErrorCatalog.create_error(
                ErrorCatalog.API_TIMEOUT,
                task_id=task_id,
                provider=provider,
                recoverable=True,
            )
        elif "auth" in error_str or "401" in error_str or "403" in error_str:
            return ErrorCatalog.create_error(
                ErrorCatalog.API_AUTHENTICATION_FAILED,
                task_id=task_id,
                provider=provider,
                recoverable=False,
            )
        elif "connection" in error_str or "connect" in error_str:
            return ErrorCatalog.create_error(
                ErrorCatalog.API_CONNECTION_FAILED,
                task_id=task_id,
                provider=provider,
                recoverable=True,
            )
        else:
            return ErrorCatalog.create_error(
                ErrorCatalog.TASK_EXECUTION_FAILED,
                details={"exception": str(exception)},
                task_id=task_id,
                provider=provider,
            )
    
    async def cancel_task(self, task_id: str) -> None:
        """Cancel a running task"""
        self._cancelled_tasks.add(task_id)
        logger.info(f"Task {task_id} marked for cancellation")
    
    def _cancelled_result(
        self,
        request: TaskRequest,
        started_at: datetime,
    ) -> TaskResult:
        """Return a cancelled task result"""
        return TaskResult(
            task_id=request.task_id,
            status=TaskStatus.CANCELLED,
            error="Task was cancelled",
            started_at=started_at,
            completed_at=datetime.utcnow(),
        )
    
    def get_active_tasks(self) -> Set[str]:
        """Get set of active task IDs"""
        return self.active_tasks.copy()
    
    def get_stats(self) -> Dict[str, Any]:
        """Get executor statistics"""
        return {
            "active": len(self.active_tasks),
            "executed": self._tasks_executed,
            "failed": self._tasks_failed,
            "rejected": self._tasks_rejected,
            "cache_hits": self._cache_hits,
            "cost_savings": f"${self._cost_savings:.4f}",
            "cache": self.cache.get_stats(),
            "optimizer": self.optimizer.get_stats(),
        }
