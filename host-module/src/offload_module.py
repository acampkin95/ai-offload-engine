"""
Dynamic Offload Module - Main Entry Point
==========================================
Lightweight on-host module for offloading AI tasks to remote engine.

This module provides a clean API for:
- Single agent tasks (code, planning, search)
- Team tasks (code review, research synthesis)
- Project offload (multi-phase with delegation)

Example:
    >>> async with DynamicOffloadModule() as module:
    ...     result = await module.code("Create a Redis wrapper")
    ...     print(result)
"""

from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Union

# Ensure shared models are importable
import sys
_project_root = Path(__file__).parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from shared.models import (
    AgentProvider,
    QualityGate,
    TaskContext,
    TaskPriority,
    TaskRequest,
    TaskResult,
    TaskStatus,
    TaskType,
    TeamType,
)
from host_module.src.core.connection import AsyncConnectionManager
from host_module.src.core.delegation_manager import DelegationStrategy, SonnetDelegationManager
from host_module.src.core.task_router import TaskQueueManager

__all__ = [
    "DynamicOffloadModule",
    "OffloadModuleConfig",
    "OFFLOAD_COMMANDS",
    "handle_command",
]

logger = logging.getLogger(__name__)


class OffloadModuleConfig:
    """
    Configuration for the Offload Module.
    
    Attributes:
        engine_host: Remote engine host (Tailscale IP)
        engine_port: Remote engine port
        max_concurrent_tasks: Maximum concurrent tasks
        rate_limit_per_minute: Rate limit for requests
        cache_results: Whether to cache results
        cache_ttl_seconds: Cache TTL in seconds
        sonnet_api_key: API key for local Sonnet delegation
        enable_local_delegation: Enable local Sonnet orchestration
    """
    
    def __init__(
        self,
        engine_host: str = "100.64.0.1",
        engine_port: int = 8765,
        max_concurrent_tasks: int = 10,
        rate_limit_per_minute: int = 60,
        cache_results: bool = True,
        cache_ttl_seconds: int = 3600,
        sonnet_api_key: Optional[str] = None,
        enable_local_delegation: bool = True,
    ) -> None:
        self.engine_host = engine_host
        self.engine_port = engine_port
        self.max_concurrent_tasks = max_concurrent_tasks
        self.rate_limit_per_minute = rate_limit_per_minute
        self.cache_results = cache_results
        self.cache_ttl_seconds = cache_ttl_seconds
        self.sonnet_api_key = sonnet_api_key or os.getenv("ANTHROPIC_API_KEY")
        self.enable_local_delegation = enable_local_delegation
    
    @classmethod
    def from_env(cls) -> OffloadModuleConfig:
        """Load configuration from environment variables."""
        return cls(
            engine_host=os.getenv("REMOTE_ENGINE_HOST", "100.64.0.1"),
            engine_port=int(os.getenv("REMOTE_ENGINE_PORT", "8765")),
            max_concurrent_tasks=int(os.getenv("MAX_CONCURRENT", "10")),
            rate_limit_per_minute=int(os.getenv("RATE_LIMIT", "60")),
            sonnet_api_key=os.getenv("ANTHROPIC_API_KEY"),
        )
    
    def __repr__(self) -> str:
        return (
            f"OffloadModuleConfig(engine={self.engine_host}:{self.engine_port}, "
            f"max_concurrent={self.max_concurrent_tasks})"
        )


class DynamicOffloadModule:
    """
    Main entry point for the AI Offload Engine.
    
    Provides a clean API for offloading AI tasks to a remote engine,
    supporting both singular and team-based execution.
    
    Example:
        >>> config = OffloadModuleConfig.from_env()
        >>> module = DynamicOffloadModule(config)
        >>> async with module.session():
        ...     result = await module.code("Write a Python parser")
        ...     review = await module.code_review(result, team_size=5)
    """
    
    def __init__(self, config: Optional[OffloadModuleConfig] = None) -> None:
        """
        Initialize the offload module.
        
        Args:
            config: Module configuration. If None, loads from environment.
        """
        self.config = config or OffloadModuleConfig.from_env()
        
        # Core components
        self.connection = AsyncConnectionManager(
            engine_host=self.config.engine_host,
            engine_port=self.config.engine_port,
        )
        self.queue = TaskQueueManager(
            connection=self.connection,
            max_concurrent=self.config.max_concurrent_tasks,
            rate_limit_per_minute=self.config.rate_limit_per_minute,
        )
        
        # Delegation manager for project offload
        self.delegation: Optional[SonnetDelegationManager] = None
        if self.config.enable_local_delegation:
            self.delegation = SonnetDelegationManager(
                queue_manager=self.queue,
                sonnet_api_key=self.config.sonnet_api_key,
            )
        
        # Result cache
        self._cache: Dict[str, TaskResult] = {}
        self._running = False
    
    async def start(self) -> None:
        """Start the offload module and connect to remote engine."""
        logger.info("Starting Dynamic Offload Module")
        await self.connection.connect()
        await self.queue.start()
        self._running = True
        logger.info(f"Connected to engine at {self.config.engine_host}:{self.config.engine_port}")
    
    async def stop(self) -> None:
        """Stop the offload module and disconnect."""
        logger.info("Stopping Dynamic Offload Module")
        self._running = False
        await self.queue.stop()
        await self.connection.disconnect()
        logger.info("Offload Module stopped")
    
    @asynccontextmanager
    async def session(self):
        """
        Context manager for module lifecycle.
        
        Example:
            >>> async with module.session():
            ...     result = await module.code("task")
        """
        await self.start()
        try:
            yield self
        finally:
            await self.stop()
    
    async def __aenter__(self) -> DynamicOffloadModule:
        """Async context manager entry."""
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.stop()

    # =========================================================================
    # Singular Task API
    # =========================================================================
    
    async def code(
        self,
        prompt: str,
        context: Optional[TaskContext] = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        wait: bool = True,
        timeout: float = 180.0,
    ) -> Union[str, str]:
        """
        Execute a coding task using Claude Opus 4.5.
        
        Best for: Complex implementations, refactoring, debugging.
        
        Args:
            prompt: Coding task description
            context: Optional project context (working dir, language, etc.)
            priority: Task priority level
            wait: If True, wait for completion; else return task_id
            timeout: Timeout in seconds
            
        Returns:
            Task result string if wait=True, else task_id
        """
        request = TaskRequest(
            task_type=TaskType.SINGLE_CODE,
            prompt=prompt,
            context=context,
            priority=priority,
            preferred_provider=AgentProvider.CLAUDE_OPUS,
            timeout_seconds=int(timeout),
        )
        
        task_id = await self.queue.submit(request)
        
        if wait:
            result = await self.queue.wait_for_completion(task_id, timeout)
            return result.result or ""
        return task_id
    
    async def plan(
        self,
        prompt: str,
        context: Optional[TaskContext] = None,
        priority: TaskPriority = TaskPriority.NORMAL,
        wait: bool = True,
        timeout: float = 300.0,
    ) -> Union[str, str]:
        """
        Execute a planning task using Claude Sonnet 4.5.
        
        Best for: Architecture design, project planning, technical specs.
        """
        request = TaskRequest(
            task_type=TaskType.COMPLEX_PLANNING,
            prompt=prompt,
            context=context,
            priority=priority,
            preferred_provider=AgentProvider.CLAUDE_SONNET,
            timeout_seconds=int(timeout),
        )
        
        task_id = await self.queue.submit(request)
        
        if wait:
            result = await self.queue.wait_for_completion(task_id, timeout)
            return result.result or ""
        return task_id
    
    async def search(
        self,
        query: str,
        deep: bool = False,
        priority: TaskPriority = TaskPriority.NORMAL,
        wait: bool = True,
        timeout: float = 60.0,
    ) -> Union[str, str]:
        """Execute a search using Perplexity Sonar."""
        task_type = TaskType.DEEP_RESEARCH if deep else TaskType.QUICK_LOOKUP
        provider = AgentProvider.PERPLEXITY_DEEP if deep else AgentProvider.PERPLEXITY_SONAR
        
        request = TaskRequest(
            task_type=task_type,
            prompt=query,
            priority=priority,
            preferred_provider=provider,
            timeout_seconds=int(timeout),
        )
        
        task_id = await self.queue.submit(request)
        
        if wait:
            result = await self.queue.wait_for_completion(task_id, timeout)
            return result.result or ""
        return task_id
    
    async def research(
        self,
        topic: str,
        plan_first: bool = True,
        priority: TaskPriority = TaskPriority.NORMAL,
        wait: bool = True,
        timeout: float = 600.0,
    ) -> Union[str, str]:
        """Execute deep research with optional planning phase."""
        task_type = TaskType.ONE_SHOT_SEARCH if plan_first else TaskType.DEEP_RESEARCH
        
        request = TaskRequest(
            task_type=task_type,
            prompt=topic,
            priority=priority,
            timeout_seconds=int(timeout),
        )
        
        task_id = await self.queue.submit(request)
        
        if wait:
            result = await self.queue.wait_for_completion(task_id, timeout)
            return result.result or ""
        return task_id

    # =========================================================================
    # Team/Collaborative Task API
    # =========================================================================
    
    async def code_review(
        self,
        code: str,
        context: Optional[TaskContext] = None,
        team_size: int = 5,
        priority: TaskPriority = TaskPriority.NORMAL,
        wait: bool = True,
        timeout: float = 600.0,
    ) -> Union[TaskResult, str]:
        """
        Execute multi-agent code review with 5 specialists.
        
        Team composition:
        - Senior Engineer (Claude Sonnet)
        - Security Analyst (DeepInfra Qwen3)
        - Code Reviewer (DeepInfra Llama)
        - QC Lead (Claude Sonnet)
        - Architect (DeepInfra Qwen3)
        """
        request = TaskRequest(
            task_type=TaskType.CODE_REVIEW,
            prompt=f"Review the following code:\n\n```\n{code}\n```",
            context=context,
            priority=priority,
            require_team=True,
            team_type=TeamType.CODE_REVIEW_TEAM,
            team_size=team_size,
            require_review=True,
            timeout_seconds=int(timeout),
        )
        
        task_id = await self.queue.submit(request)
        
        if wait:
            return await self.queue.wait_for_completion(task_id, timeout)
        return task_id
    
    async def parallel_research(
        self,
        topic: str,
        context: Optional[TaskContext] = None,
        team_size: int = 6,
        priority: TaskPriority = TaskPriority.NORMAL,
        wait: bool = True,
        timeout: float = 900.0,
    ) -> Union[TaskResult, str]:
        """
        Execute parallel research with debate and synthesis.
        
        Workflow: Plan → Research → Debate → Review → Synthesize
        """
        request = TaskRequest(
            task_type=TaskType.PARALLEL_RESEARCH,
            prompt=topic,
            context=context,
            priority=priority,
            require_team=True,
            team_type=TeamType.RESEARCH_SYNTHESIS,
            team_size=team_size,
            timeout_seconds=int(timeout),
        )
        
        task_id = await self.queue.submit(request)
        
        if wait:
            return await self.queue.wait_for_completion(task_id, timeout)
        return task_id
    
    async def complex_reasoning(
        self,
        task: str,
        context: Optional[TaskContext] = None,
        quality_gates: Optional[List[str]] = None,
        team_size: int = 8,
        priority: TaskPriority = TaskPriority.NORMAL,
        wait: bool = True,
        timeout: float = 1200.0,
    ) -> Union[TaskResult, str]:
        """Execute complex reasoning chain for granular project plans."""
        gates: List[QualityGate] = []
        if quality_gates:
            for i, gate in enumerate(quality_gates):
                gates.append(QualityGate(
                    gate_id=f"gate_{i}",
                    name=gate,
                    criteria=[gate],
                ))
        
        request = TaskRequest(
            task_type=TaskType.COMPLEX_REASONING,
            prompt=task,
            context=context,
            priority=priority,
            require_team=True,
            team_type=TeamType.PROJECT_DEVELOPMENT,
            team_size=team_size,
            quality_gates=gates,
            require_review=True,
            timeout_seconds=int(timeout),
        )
        
        task_id = await self.queue.submit(request)
        
        if wait:
            return await self.queue.wait_for_completion(task_id, timeout)
        return task_id

    # =========================================================================
    # Project Offload API
    # =========================================================================
    
    async def offload_project(
        self,
        name: str,
        description: str,
        working_directory: str,
        language: Optional[str] = None,
        framework: Optional[str] = None,
        strategy: DelegationStrategy = DelegationStrategy.HIERARCHICAL,
        on_phase_complete: Optional[Callable[[str, int], Awaitable[None]]] = None,
    ) -> str:
        """
        Offload an entire project to remote teams (up to 2 teams × 12 agents).
        """
        if not self.delegation:
            raise RuntimeError("Delegation manager not enabled")
        
        context = TaskContext(
            working_directory=working_directory,
            language=language,
            framework=framework,
        )
        
        project = await self.delegation.create_project(
            name=name,
            description=description,
            context=context,
            strategy=strategy,
            auto_start=True,
        )
        
        asyncio.create_task(
            self.delegation.run_project(
                project.project_id,
                on_phase_complete=on_phase_complete,
            )
        )
        
        return project.project_id
    
    async def get_project_status(self, project_id: str) -> Dict[str, Any]:
        """Get status of an offloaded project."""
        if not self.delegation:
            return {"error": "Delegation manager not enabled"}
        
        project = self.delegation._projects.get(project_id)
        if not project:
            return {"error": "Project not found"}
        
        return {
            "project_id": project.project_id,
            "name": project.name,
            "status": project.status,
            "current_phase": project.current_phase,
            "total_phases": len(project.phases),
            "phases": [
                {
                    "name": p.name,
                    "status": p.status.value,
                    "tasks": len(p.tasks),
                    "results": len(p.results),
                }
                for p in project.phases
            ],
        }

    # =========================================================================
    # Utility Methods
    # =========================================================================
    
    async def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        """Get current status of a task."""
        return await self.queue.get_status(task_id)
    
    async def get_task_result(self, task_id: str) -> Optional[TaskResult]:
        """Get result of a completed task."""
        return await self.queue.get_result(task_id)
    
    async def cancel_task(self, task_id: str) -> bool:
        """Cancel a running or queued task."""
        return await self.queue.cancel(task_id)
    
    @property
    def is_connected(self) -> bool:
        """Check if connected to remote engine."""
        return self.connection.is_connected
    
    @property
    def stats(self) -> Dict[str, Any]:
        """Get module statistics."""
        return {
            "connected": self.is_connected,
            "queue": self.queue.stats,
            "messages_sent": self.connection.messages_sent,
            "messages_received": self.connection.messages_received,
        }


# =============================================================================
# CLI Commands / Triggers
# =============================================================================

OFFLOAD_COMMANDS: Dict[str, str] = {
    "/offload code": "code",
    "/offload plan": "plan",
    "/offload search": "search",
    "/offload research": "research",
    "/offload review": "code_review",
    "/offload parallel": "parallel_research",
    "/offload complex": "complex_reasoning",
    "/offload project": "offload_project",
}


async def handle_command(
    module: DynamicOffloadModule,
    command: str,
    args: str,
) -> str:
    """Handle CLI command from IDE integration."""
    cmd = OFFLOAD_COMMANDS.get(command.lower())
    if not cmd:
        return f"Unknown command: {command}"
    
    method = getattr(module, cmd, None)
    if not method:
        return f"Method not found: {cmd}"
    
    try:
        result = await method(args)
        return str(result)
    except Exception as e:
        logger.exception(f"Command failed: {command}")
        return f"Error: {e}"
