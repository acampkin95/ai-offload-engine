"""
Task Router and Queue Manager
==============================
Intelligent task routing, queueing, and lifecycle management
"""

import asyncio
import logging
from typing import Optional, Dict, List, Callable, Awaitable, Any
from datetime import datetime, timedelta
from collections import defaultdict
from dataclasses import dataclass, field
import heapq

import sys
sys.path.insert(0, '/Users/alex/Projects/ai-offload-engine')
from shared.models import (
    TaskRequest, TaskResult, TaskType, TaskPriority, TaskStatus,
    AgentProvider, TeamType, ProtocolMessage, EngineEvent
)
from host_module.src.core.connection import AsyncConnectionManager

logger = logging.getLogger(__name__)


@dataclass(order=True)
class PrioritizedTask:
    """Task wrapper for priority queue"""
    priority_value: int
    submitted_at: datetime = field(compare=False)
    request: TaskRequest = field(compare=False)
    
    @classmethod
    def from_request(cls, request: TaskRequest) -> "PrioritizedTask":
        priority_map = {
            TaskPriority.CRITICAL: 0,
            TaskPriority.HIGH: 1,
            TaskPriority.NORMAL: 2,
            TaskPriority.LOW: 3,
            TaskPriority.BATCH: 4
        }
        return cls(
            priority_value=priority_map.get(request.priority, 2),
            submitted_at=datetime.utcnow(),
            request=request
        )


class TaskRouter:
    """
    Routes tasks to appropriate handlers based on type and requirements.
    Determines whether to use singular agents or spin up teams.
    """
    
    # Default routing table
    ROUTING_TABLE: Dict[TaskType, Dict[str, Any]] = {
        TaskType.SINGLE_CODE: {
            "provider": AgentProvider.CLAUDE_OPUS,
            "team_required": False,
            "timeout": 180
        },
        TaskType.COMPLEX_PLANNING: {
            "provider": AgentProvider.CLAUDE_SONNET,
            "team_required": False,
            "timeout": 300
        },
        TaskType.QUICK_LOOKUP: {
            "provider": AgentProvider.PERPLEXITY_SONAR,
            "team_required": False,
            "timeout": 30
        },
        TaskType.ONE_SHOT_SEARCH: {
            "provider": AgentProvider.PERPLEXITY_SONAR,
            "team_required": False,
            "timeout": 60,
            "chain": ["plan", "search", "reason", "synthesize"]
        },
        TaskType.DEEP_RESEARCH: {
            "provider": AgentProvider.PERPLEXITY_DEEP,
            "team_required": False,
            "timeout": 600
        },
        TaskType.CODE_REVIEW: {
            "provider": AgentProvider.CLAUDE_SONNET,
            "team_required": True,
            "team_type": TeamType.CODE_REVIEW_TEAM,
            "team_size": 5,
            "timeout": 600
        },
        TaskType.PARALLEL_RESEARCH: {
            "provider": AgentProvider.CLAUDE_SONNET,
            "team_required": True,
            "team_type": TeamType.RESEARCH_SYNTHESIS,
            "team_size": 6,
            "timeout": 900,
            "workflow": "debate_synthesis"
        },
        TaskType.COMPLEX_REASONING: {
            "provider": AgentProvider.CLAUDE_SONNET,
            "team_required": True,
            "team_type": TeamType.PROJECT_DEVELOPMENT,
            "team_size": 8,
            "timeout": 1200,
            "workflow": "granular_planning"
        },
        TaskType.PROJECT_OFFLOAD: {
            "provider": AgentProvider.CLAUDE_SONNET,
            "team_required": True,
            "team_type": TeamType.PROJECT_DEVELOPMENT,
            "team_size": 12,
            "timeout": 3600,
            "workflow": "full_project"
        }
    }
    
    def __init__(self):
        self._custom_routes: Dict[str, Callable] = {}
    
    def get_route(self, request: TaskRequest) -> Dict[str, Any]:
        """Get routing configuration for a task"""
        route = self.ROUTING_TABLE.get(request.task_type, {}).copy()
        
        # Apply overrides from request
        if request.preferred_provider:
            route["provider"] = request.preferred_provider
        if request.require_team:
            route["team_required"] = True
        if request.team_type:
            route["team_type"] = request.team_type
        if request.team_size:
            route["team_size"] = request.team_size
        if request.timeout_seconds:
            route["timeout"] = request.timeout_seconds
            
        return route
    
    def requires_team(self, request: TaskRequest) -> bool:
        """Determine if task requires team spin-up"""
        route = self.get_route(request)
        return route.get("team_required", False)
    
    def get_team_config(self, request: TaskRequest) -> Optional[TeamType]:
        """Get team configuration for task"""
        route = self.get_route(request)
        return route.get("team_type")


class TaskQueueManager:
    """
    Manages task queues with priority scheduling and rate limiting.
    Handles task lifecycle from submission to completion.
    """
    
    def __init__(
        self,
        connection: AsyncConnectionManager,
        max_concurrent: int = 10,
        rate_limit_per_minute: int = 60
    ):
        self.connection = connection
        self.max_concurrent = max_concurrent
        self.rate_limit = rate_limit_per_minute
        
        # Queues
        self._priority_queue: List[PrioritizedTask] = []
        self._active_tasks: Dict[str, TaskRequest] = {}
        self._completed_tasks: Dict[str, TaskResult] = {}
        
        # Rate limiting
        self._request_times: List[datetime] = []
        
        # Callbacks
        self._completion_callbacks: Dict[str, List[Callable[[TaskResult], Awaitable[None]]]] = defaultdict(list)
        self._progress_callbacks: Dict[str, List[Callable[[str, float], Awaitable[None]]]] = defaultdict(list)
        
        # Router
        self.router = TaskRouter()
        
        # Background processor
        self._processor_task: Optional[asyncio.Task] = None
        self._running = False
        
        # Register handlers
        self._register_handlers()
    
    def _register_handlers(self):
        """Register handlers for engine events"""
        self.connection.register_handler(
            EngineEvent.TASK_COMPLETED, 
            self._handle_task_completed
        )
        self.connection.register_handler(
            EngineEvent.TASK_FAILED,
            self._handle_task_failed
        )
        self.connection.register_handler(
            EngineEvent.TASK_PROGRESS,
            self._handle_task_progress
        )
    
    async def start(self):
        """Start the queue processor"""
        self._running = True
        self._processor_task = asyncio.create_task(self._process_queue())
        logger.info("Task queue manager started")
    
    async def stop(self):
        """Stop the queue processor"""
        self._running = False
        if self._processor_task:
            self._processor_task.cancel()
            try:
                await self._processor_task
            except asyncio.CancelledError:
                pass
        logger.info("Task queue manager stopped")
    
    async def submit(
        self,
        request: TaskRequest,
        on_complete: Optional[Callable[[TaskResult], Awaitable[None]]] = None,
        on_progress: Optional[Callable[[str, float], Awaitable[None]]] = None
    ) -> str:
        """Submit a task to the queue"""
        # Add to priority queue
        prioritized = PrioritizedTask.from_request(request)
        heapq.heappush(self._priority_queue, prioritized)
        
        # Register callbacks
        if on_complete:
            self._completion_callbacks[request.task_id].append(on_complete)
        if on_progress:
            self._progress_callbacks[request.task_id].append(on_progress)
        
        logger.info(f"Task queued: {request.task_id} ({request.task_type})")
        return request.task_id
    
    async def cancel(self, task_id: str) -> bool:
        """Cancel a task"""
        # Remove from queue if pending
        self._priority_queue = [
            t for t in self._priority_queue 
            if t.request.task_id != task_id
        ]
        heapq.heapify(self._priority_queue)
        
        # Cancel if active
        if task_id in self._active_tasks:
            await self.connection.cancel_task(task_id)
            del self._active_tasks[task_id]
            logger.info(f"Task cancelled: {task_id}")
            return True
        
        return False
    
    async def get_status(self, task_id: str) -> Optional[TaskStatus]:
        """Get task status"""
        if task_id in self._completed_tasks:
            return self._completed_tasks[task_id].status
        if task_id in self._active_tasks:
            return TaskStatus.IN_PROGRESS
        for task in self._priority_queue:
            if task.request.task_id == task_id:
                return TaskStatus.QUEUED
        return None
    
    async def get_result(self, task_id: str) -> Optional[TaskResult]:
        """Get task result if completed"""
        return self._completed_tasks.get(task_id)
    
    async def wait_for_completion(
        self, 
        task_id: str, 
        timeout: float = 300.0
    ) -> TaskResult:
        """Wait for task to complete"""
        future = asyncio.get_event_loop().create_future()
        
        async def on_complete(result: TaskResult):
            if not future.done():
                future.set_result(result)
        
        self._completion_callbacks[task_id].append(on_complete)
        
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        finally:
            self._completion_callbacks[task_id] = [
                cb for cb in self._completion_callbacks[task_id]
                if cb != on_complete
            ]
    
    def _check_rate_limit(self) -> bool:
        """Check if we're within rate limits"""
        now = datetime.utcnow()
        cutoff = now - timedelta(minutes=1)
        self._request_times = [t for t in self._request_times if t > cutoff]
        return len(self._request_times) < self.rate_limit
    
    async def _process_queue(self):
        """Background task to process queued tasks"""
        while self._running:
            try:
                # Check if we can process more
                if len(self._active_tasks) >= self.max_concurrent:
                    await asyncio.sleep(0.1)
                    continue
                
                # Check rate limit
                if not self._check_rate_limit():
                    await asyncio.sleep(1.0)
                    continue
                
                # Get next task
                if not self._priority_queue:
                    await asyncio.sleep(0.1)
                    continue
                
                prioritized = heapq.heappop(self._priority_queue)
                request = prioritized.request
                
                # Dispatch to engine
                await self._dispatch_task(request)
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Queue processing error: {e}")
                await asyncio.sleep(1.0)
    
    async def _dispatch_task(self, request: TaskRequest):
        """Dispatch task to remote engine"""
        try:
            # Track active
            self._active_tasks[request.task_id] = request
            self._request_times.append(datetime.utcnow())
            
            # Check if team needed
            route = self.router.get_route(request)
            if route.get("team_required"):
                request.require_team = True
                request.team_type = route.get("team_type")
                request.team_size = route.get("team_size", 5)
            
            # Submit to engine
            await self.connection.submit_task(request)
            logger.info(f"Task dispatched: {request.task_id}")
            
        except Exception as e:
            logger.error(f"Dispatch failed for {request.task_id}: {e}")
            # Return to queue
            del self._active_tasks[request.task_id]
            prioritized = PrioritizedTask.from_request(request)
            heapq.heappush(self._priority_queue, prioritized)
    
    async def _handle_task_completed(self, message: ProtocolMessage):
        """Handle task completion event"""
        if not message.task_result:
            return
        
        result = message.task_result
        task_id = result.task_id
        
        # Move from active to completed
        self._active_tasks.pop(task_id, None)
        self._completed_tasks[task_id] = result
        
        # Invoke callbacks
        for callback in self._completion_callbacks.get(task_id, []):
            try:
                await callback(result)
            except Exception as e:
                logger.error(f"Completion callback error: {e}")
        
        # Cleanup
        self._completion_callbacks.pop(task_id, None)
        self._progress_callbacks.pop(task_id, None)
        
        logger.info(f"Task completed: {task_id}")
    
    async def _handle_task_failed(self, message: ProtocolMessage):
        """Handle task failure event"""
        if not message.task_result:
            return
        
        result = message.task_result
        result.status = TaskStatus.FAILED
        await self._handle_task_completed(message)
    
    async def _handle_task_progress(self, message: ProtocolMessage):
        """Handle task progress event"""
        task_id = message.task_id
        progress = message.progress or 0.0
        
        for callback in self._progress_callbacks.get(task_id, []):
            try:
                await callback(task_id, progress)
            except Exception as e:
                logger.error(f"Progress callback error: {e}")
    
    @property
    def queue_depth(self) -> int:
        return len(self._priority_queue)
    
    @property
    def active_count(self) -> int:
        return len(self._active_tasks)
    
    @property
    def stats(self) -> Dict[str, Any]:
        return {
            "queued": self.queue_depth,
            "active": self.active_count,
            "completed": len(self._completed_tasks),
            "rate_current": len(self._request_times),
            "rate_limit": self.rate_limit
        }
