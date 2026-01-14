"""
Remote Engine Server v0.2
=========================
Production-ready FastAPI WebSocket server with quality gates and error handling.

New in v0.2:
- Quality gate validation for external API prompts
- Structured error handling with retry support
- Validation events (TASK_VALIDATED, TASK_REJECTED)
- Enhanced metrics and monitoring

Run with:
    python -m remote_engine.src.engine_server
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Ensure imports work
_project_root = Path(__file__).parent.parent.parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from shared.models import (
    EngineCommand,
    EngineEvent,
    ErrorCatalog,
    ErrorSeverity,
    ExternalPromptRequest,
    OffloadError,
    ProtocolMessage,
    QualityGateStatus,
    TaskRequest,
    TaskResult,
    TaskStatus,
    TeamConfig,
)
from shared.validators import get_validator, GateRegistry
from shared.cache import get_cache, CacheConfig
from shared.cost_optimizer import get_optimizer, CostConfig
from shared.prompt_processor import get_processor, ProcessorConfig
from remote_engine.src.agents.pool_manager import AgentPoolManager, get_pool_manager
from remote_engine.src.orchestration.task_executor import TaskExecutor
from remote_engine.src.orchestration.team_orchestrator import TeamOrchestrator

__all__ = ["app", "RemoteEngine", "main"]
__version__ = "0.2.0"

# Configure logging
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


class ConnectionManager:
    """Manages WebSocket connections from host modules"""
    
    def __init__(self) -> None:
        self.active_connections: Dict[str, WebSocket] = {}
        self._lock = asyncio.Lock()
    
    async def connect(self, websocket: WebSocket, client_id: str) -> None:
        await websocket.accept()
        async with self._lock:
            self.active_connections[client_id] = websocket
        logger.info(f"Client connected: {client_id} (total: {len(self.active_connections)})")
    
    async def disconnect(self, client_id: str) -> None:
        async with self._lock:
            self.active_connections.pop(client_id, None)
        logger.info(f"Client disconnected: {client_id}")
    
    async def send_message(self, client_id: str, message: ProtocolMessage) -> bool:
        websocket = self.active_connections.get(client_id)
        if websocket:
            try:
                await websocket.send_text(message.model_dump_json())
                return True
            except Exception as e:
                logger.warning(f"Failed to send to {client_id}: {e}")
        return False
    
    async def broadcast(self, message: ProtocolMessage) -> int:
        sent = 0
        for client_id in list(self.active_connections.keys()):
            if await self.send_message(client_id, message):
                sent += 1
        return sent
    
    @property
    def client_count(self) -> int:
        return len(self.active_connections)


class RemoteEngine:
    """
    Core engine v0.2 with quality gates and structured error handling.
    
    Capabilities:
    - Up to 2 concurrent teams (8-12 agents each)
    - Quality gate validation for external prompts
    - Structured error handling with retry logic
    - Multi-provider support with fallback
    """
    
    MAX_TEAMS = 2
    MIN_TEAM_SIZE = 8
    MAX_TEAM_SIZE = 12
    
    def __init__(self) -> None:
        self.connection_manager = ConnectionManager()
        
        # Components
        self.pool_manager: Optional[AgentPoolManager] = None
        self.team_orchestrator: Optional[TeamOrchestrator] = None
        self.task_executor: Optional[TaskExecutor] = None
        self.validator = get_validator()
        
        # State
        self.active_tasks: Dict[str, TaskRequest] = {}
        self.active_teams: Dict[str, TeamConfig] = {}
        self.task_results: Dict[str, TaskResult] = {}
        
        # Background processing
        self._running = False
        self._task_queue: asyncio.Queue[tuple[str, TaskRequest]] = asyncio.Queue()
        self._worker_tasks: list[asyncio.Task] = []
        
        # Metrics
        self._started_at: Optional[datetime] = None
        self._tasks_processed = 0
        self._tasks_validated = 0
        self._tasks_rejected = 0
    
    async def start(self) -> None:
        """Initialize and start the engine"""
        logger.info("=" * 60)
        logger.info(f"Starting AI Multi-Agent Engine v{__version__}")
        logger.info("=" * 60)
        
        # Initialize components
        self.pool_manager = await get_pool_manager()
        self.team_orchestrator = TeamOrchestrator(self.pool_manager)
        self.task_executor = TaskExecutor(self.pool_manager, self.team_orchestrator)
        
        # Initialize quality gate registry
        GateRegistry.initialize_defaults()
        logger.info(f"Quality gates initialized: {len(GateRegistry._chains)} chains")
        
        # Start workers
        self._running = True
        self._started_at = datetime.utcnow()
        
        num_workers = int(os.getenv("NUM_WORKERS", "3"))
        for i in range(num_workers):
            task = asyncio.create_task(self._task_worker(f"worker-{i}"))
            self._worker_tasks.append(task)
        
        logger.info(f"Engine started with {num_workers} workers")
        logger.info(f"Max teams: {self.MAX_TEAMS}, Max agents/team: {self.MAX_TEAM_SIZE}")
    
    async def stop(self) -> None:
        """Gracefully shutdown the engine"""
        logger.info("Stopping Remote Engine...")
        
        self._running = False
        
        for task in self._worker_tasks:
            task.cancel()
        
        if self._worker_tasks:
            await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        
        if self.team_orchestrator:
            await self.team_orchestrator.dissolve_all_teams()
        
        if self.pool_manager:
            await self.pool_manager.shutdown()
        
        logger.info(f"Engine stopped. Processed {self._tasks_processed} tasks.")
    
    async def handle_message(self, client_id: str, raw_message: str) -> None:
        """Process incoming message from host"""
        correlation_id: Optional[str] = None
        
        try:
            message = ProtocolMessage.model_validate_json(raw_message)
            correlation_id = message.correlation_id
            
            handlers = {
                EngineCommand.SUBMIT_TASK: self._handle_submit_task,
                EngineCommand.CANCEL_TASK: self._handle_cancel_task,
                EngineCommand.GET_STATUS: self._handle_get_status,
                EngineCommand.SPIN_UP_TEAM: self._handle_spin_up_team,
                EngineCommand.DISSOLVE_TEAM: self._handle_dissolve_team,
                EngineCommand.VALIDATE_PROMPT: self._handle_validate_prompt,
                EngineCommand.PING: self._handle_ping,
                EngineCommand.SHUTDOWN: lambda c, m: self.stop(),
            }
            
            handler = handlers.get(message.command)
            if handler:
                await handler(client_id, message)
            else:
                logger.warning(f"Unknown command: {message.command}")
                
        except Exception as e:
            logger.exception(f"Message handling error: {e}")
            error = ErrorCatalog.create_error(
                ErrorCatalog.INTERNAL_ERROR,
                details={"exception": str(e)},
            )
            await self._send_error(client_id, error, correlation_id)
    
    async def _handle_submit_task(self, client_id: str, message: ProtocolMessage) -> None:
        """Handle task submission with validation"""
        request = message.task_request
        if not request:
            await self._send_error(
                client_id,
                ErrorCatalog.create_error(
                    ErrorCatalog.CONTEXT_INVALID,
                    details={"reason": "No task_request provided"},
                ),
                message.correlation_id,
            )
            return
        
        # Track request
        self.active_tasks[request.task_id] = request
        
        # Send queued acknowledgment
        await self.connection_manager.send_message(
            client_id,
            ProtocolMessage(
                event=EngineEvent.TASK_QUEUED,
                task_id=request.task_id,
                correlation_id=message.correlation_id,
            ),
        )
        
        # Queue for processing
        await self._task_queue.put((client_id, request))
        logger.debug(f"Task queued: {request.task_id} ({request.task_type})")
    
    async def _handle_validate_prompt(self, client_id: str, message: ProtocolMessage) -> None:
        """Handle prompt validation request (without execution)"""
        prompt_request = message.external_prompt
        if not prompt_request:
            await self._send_error(
                client_id,
                ErrorCatalog.create_error(
                    ErrorCatalog.PROMPT_EMPTY,
                    details={"reason": "No prompt provided"},
                ),
                message.correlation_id,
            )
            return
        
        # Validate
        validation = await self.validator.validate_external_prompt(prompt_request)
        
        # Send validation result
        event = EngineEvent.TASK_VALIDATED if validation.passed else EngineEvent.TASK_REJECTED
        
        await self.connection_manager.send_message(
            client_id,
            ProtocolMessage(
                event=event,
                status_message="Validation passed" if validation.passed else "Validation failed",
                correlation_id=message.correlation_id,
                task_id=prompt_request.request_id,
            ),
        )
        
        # Send individual gate results
        for gate_result in validation.results:
            gate_event = EngineEvent.GATE_PASSED if gate_result.status == QualityGateStatus.PASSED else EngineEvent.GATE_FAILED
            await self.connection_manager.send_message(
                client_id,
                ProtocolMessage(
                    event=gate_event,
                    gate_result=gate_result,
                    correlation_id=message.correlation_id,
                ),
            )
    
    async def _handle_cancel_task(self, client_id: str, message: ProtocolMessage) -> None:
        """Handle task cancellation"""
        task_id = message.task_id
        if not task_id:
            return
        
        self.active_tasks.pop(task_id, None)
        if self.task_executor:
            await self.task_executor.cancel_task(task_id)
        
        logger.info(f"Task cancelled: {task_id}")
    
    async def _handle_get_status(self, client_id: str, message: ProtocolMessage) -> None:
        """Handle status request"""
        task_id = message.task_id
        if not task_id:
            return
        
        if task_id in self.task_results:
            status = self.task_results[task_id].status
        elif task_id in self.active_tasks:
            status = TaskStatus.IN_PROGRESS
        else:
            status = TaskStatus.PENDING
        
        await self.connection_manager.send_message(
            client_id,
            ProtocolMessage(
                event=EngineEvent.TASK_PROGRESS,
                task_id=task_id,
                status_message=status.value,
                correlation_id=message.correlation_id,
            ),
        )
    
    async def _handle_spin_up_team(self, client_id: str, message: ProtocolMessage) -> None:
        """Handle team spin-up request"""
        config = message.team_config
        if not config:
            await self._send_error(
                client_id,
                ErrorCatalog.create_error(
                    ErrorCatalog.CONTEXT_INVALID,
                    details={"reason": "No team_config provided"},
                ),
                message.correlation_id,
            )
            return
        
        if len(self.active_teams) >= self.MAX_TEAMS:
            await self._send_error(
                client_id,
                ErrorCatalog.create_error(
                    ErrorCatalog.TEAM_CREATION_FAILED,
                    details={"reason": f"Max teams ({self.MAX_TEAMS}) reached"},
                ),
                message.correlation_id,
            )
            return
        
        config.max_agents = max(min(config.max_agents, self.MAX_TEAM_SIZE), self.MIN_TEAM_SIZE)
        
        if self.team_orchestrator:
            team = await self.team_orchestrator.create_team(config)
            self.active_teams[team.team_id] = team
            
            await self.connection_manager.send_message(
                client_id,
                ProtocolMessage(
                    event=EngineEvent.TEAM_READY,
                    team_config=team,
                    correlation_id=message.correlation_id,
                ),
            )
            logger.info(f"Team created: {team.team_id} ({len(team.agents)} agents)")
    
    async def _handle_dissolve_team(self, client_id: str, message: ProtocolMessage) -> None:
        """Handle team dissolution"""
        if not message.team_config or not message.team_config.team_id:
            return
        
        team_id = message.team_config.team_id
        if team_id in self.active_teams:
            if self.team_orchestrator:
                await self.team_orchestrator.dissolve_team(team_id)
            del self.active_teams[team_id]
            logger.info(f"Team dissolved: {team_id}")
    
    async def _handle_ping(self, client_id: str, message: ProtocolMessage) -> None:
        """Handle heartbeat ping"""
        await self.connection_manager.send_message(
            client_id,
            ProtocolMessage(
                event=EngineEvent.HEARTBEAT,
                correlation_id=message.correlation_id,
                status_message="pong",
            ),
        )
    
    async def _send_error(
        self,
        client_id: str,
        error: OffloadError,
        correlation_id: Optional[str] = None,
    ) -> None:
        """Send error message to client"""
        await self.connection_manager.send_message(
            client_id,
            ProtocolMessage(
                event=EngineEvent.ERROR,
                error=error,
                status_message=error.message,
                correlation_id=correlation_id,
            ),
        )
    
    async def _task_worker(self, worker_id: str) -> None:
        """Background worker processing task queue"""
        logger.debug(f"{worker_id} started")
        
        while self._running:
            try:
                try:
                    client_id, request = await asyncio.wait_for(
                        self._task_queue.get(),
                        timeout=1.0,
                    )
                except asyncio.TimeoutError:
                    continue
                
                logger.info(f"{worker_id} processing: {request.task_id}")
                
                # Notify started
                await self.connection_manager.send_message(
                    client_id,
                    ProtocolMessage(
                        event=EngineEvent.TASK_STARTED,
                        task_id=request.task_id,
                    ),
                )
                
                # Execute with validation
                result = await self.task_executor.execute(request)
                self.task_results[request.task_id] = result
                
                # Send gate results if any
                for gate_result in result.gate_results:
                    gate_event = (
                        EngineEvent.GATE_PASSED 
                        if gate_result.status == QualityGateStatus.PASSED 
                        else EngineEvent.GATE_FAILED
                    )
                    await self.connection_manager.send_message(
                        client_id,
                        ProtocolMessage(
                            event=gate_event,
                            gate_result=gate_result,
                            task_id=request.task_id,
                        ),
                    )
                
                # Determine final event
                if result.status == TaskStatus.REJECTED:
                    self._tasks_rejected += 1
                    event = EngineEvent.TASK_REJECTED
                elif result.status == TaskStatus.COMPLETED:
                    self._tasks_processed += 1
                    event = EngineEvent.TASK_COMPLETED
                else:
                    event = EngineEvent.TASK_FAILED
                
                await self.connection_manager.send_message(
                    client_id,
                    ProtocolMessage(
                        event=event,
                        task_result=result,
                        correlation_id=request.task_id,
                    ),
                )
                
                log_msg = f"Task {result.status.value}: {request.task_id}"
                if result.errors:
                    log_msg += f" ({len(result.errors)} errors)"
                logger.info(log_msg)
                
                self.active_tasks.pop(request.task_id, None)
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.exception(f"{worker_id} error: {e}")
                await asyncio.sleep(1.0)
        
        logger.debug(f"{worker_id} stopped")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get engine statistics"""
        uptime = None
        if self._started_at:
            uptime = (datetime.utcnow() - self._started_at).total_seconds()
        
        executor_stats = self.task_executor.get_stats() if self.task_executor else {}
        
        return {
            "version": __version__,
            "uptime_seconds": uptime,
            "tasks": {
                "active": len(self.active_tasks),
                "completed": self._tasks_processed,
                "rejected": self._tasks_rejected,
                "queue_depth": self._task_queue.qsize(),
                **executor_stats,
            },
            "teams": {
                "active": len(self.active_teams),
                "max": self.MAX_TEAMS,
            },
            "quality_gates": {
                "chains": len(GateRegistry._chains),
                "default": GateRegistry._default_chain,
            },
            "connections": self.connection_manager.client_count,
            "pools": self.pool_manager.get_pool_stats() if self.pool_manager else {},
        }


# =============================================================================
# FastAPI Application
# =============================================================================

engine = RemoteEngine()


@asynccontextmanager
async def lifespan(app: FastAPI):
    await engine.start()
    yield
    await engine.stop()


app = FastAPI(
    title="AI Multi-Agent Engine",
    description="Remote engine for offloaded AI tasks with quality gates and multi-agent teams",
    version=__version__,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# HTTP Endpoints for external API access

class ValidateRequest(BaseModel):
    """Request body for prompt validation endpoint"""
    prompt: str
    source: str = "http_api"
    chain: Optional[str] = "external_api_default"


class ValidateResponse(BaseModel):
    """Response from prompt validation"""
    passed: bool
    request_id: str
    summary: Dict[str, Any]
    errors: list = []


@app.post("/api/v1/validate", response_model=ValidateResponse)
async def validate_prompt(request: ValidateRequest) -> ValidateResponse:
    """
    Validate a prompt through quality gates without execution.
    
    Use this to pre-validate external prompts before submission.
    """
    external_request = ExternalPromptRequest(
        prompt=request.prompt,
        source=request.source,
        quality_gate_chain=request.chain,
    )
    
    validation = await engine.validator.validate_external_prompt(external_request)
    
    return ValidateResponse(
        passed=validation.passed,
        request_id=external_request.request_id,
        summary=validation.get_summary(),
        errors=[e.model_dump() for e in validation.errors],
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    """Main WebSocket endpoint for host connections"""
    client_id = websocket.headers.get("x-client-id", str(id(websocket)))
    
    await engine.connection_manager.connect(websocket, client_id)
    try:
        while True:
            data = await websocket.receive_text()
            await engine.handle_message(client_id, data)
    except WebSocketDisconnect:
        await engine.connection_manager.disconnect(client_id)


@app.get("/health")
async def health_check() -> Dict[str, Any]:
    """Health check endpoint"""
    return {
        "status": "healthy",
        "version": __version__,
        "active_tasks": len(engine.active_tasks),
        "active_teams": len(engine.active_teams),
        "connections": engine.connection_manager.client_count,
    }


@app.get("/stats")
async def get_stats() -> Dict[str, Any]:
    """Get detailed engine statistics"""
    return engine.get_stats()


@app.get("/gates")
async def get_gates() -> Dict[str, Any]:
    """Get available quality gate chains"""
    return {
        "chains": list(GateRegistry._chains.keys()),
        "default": GateRegistry._default_chain,
    }


@app.get("/cache")
async def get_cache_stats() -> Dict[str, Any]:
    """Get cache statistics"""
    cache = get_cache()
    return cache.get_stats()


@app.post("/cache/clear")
async def clear_cache() -> Dict[str, Any]:
    """Clear all cached responses"""
    cache = get_cache()
    count = await cache.clear()
    return {"cleared": count, "status": "success"}


@app.get("/costs")
async def get_cost_stats() -> Dict[str, Any]:
    """Get cost optimization statistics"""
    optimizer = get_optimizer()
    return optimizer.get_stats()


@app.get("/budget")
async def get_budget_status() -> Dict[str, Any]:
    """Get current budget status"""
    optimizer = get_optimizer()
    if optimizer.budget:
        return optimizer.budget.get_status()
    return {"enabled": False}


@app.get("/")
async def root() -> Dict[str, str]:
    """Root endpoint with service info"""
    return {
        "service": "AI Multi-Agent Engine",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
        "validate": "/api/v1/validate",
        "websocket": "/ws",
    }


def main() -> None:
    """Run the engine server"""
    host = os.getenv("ENGINE_HOST", "0.0.0.0")
    port = int(os.getenv("ENGINE_PORT", "8765"))
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "remote_engine.src.engine_server:app",
        host=host,
        port=port,
        reload=False,
        log_level="info",
        access_log=True,
    )


if __name__ == "__main__":
    main()
