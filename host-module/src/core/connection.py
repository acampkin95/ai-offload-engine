"""
Async Connection Manager
========================
High-performance async WebSocket connection to Remote Engine over Tailscale
"""

import asyncio
import json
import logging
from typing import Optional, Callable, Dict, Any, Awaitable
from datetime import datetime, timedelta
import websockets
from websockets.client import WebSocketClientProtocol
from contextlib import asynccontextmanager
import backoff

import sys
sys.path.insert(0, '/Users/alex/Projects/ai-offload-engine')
from shared.models import (
    ProtocolMessage, EngineCommand, EngineEvent, 
    TaskRequest, TaskResult, TeamConfig
)

logger = logging.getLogger(__name__)


class ConnectionState:
    """Connection state tracking"""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    RECONNECTING = "reconnecting"
    FAILED = "failed"


class CircuitBreaker:
    """Circuit breaker for connection resilience"""
    
    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout: int = 30,
        half_open_max_calls: int = 3
    ):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.half_open_max_calls = half_open_max_calls
        
        self.failures = 0
        self.last_failure: Optional[datetime] = None
        self.state = "closed"
        self.half_open_calls = 0
    
    def record_success(self):
        """Record successful operation"""
        self.failures = 0
        self.state = "closed"
        self.half_open_calls = 0
    
    def record_failure(self):
        """Record failed operation"""
        self.failures += 1
        self.last_failure = datetime.utcnow()
        
        if self.failures >= self.failure_threshold:
            self.state = "open"
            logger.warning(f"Circuit breaker opened after {self.failures} failures")
    
    def can_execute(self) -> bool:
        """Check if operation should proceed"""
        if self.state == "closed":
            return True
        
        if self.state == "open":
            if self.last_failure and \
               datetime.utcnow() - self.last_failure > timedelta(seconds=self.recovery_timeout):
                self.state = "half-open"
                self.half_open_calls = 0
                return True
            return False
        
        if self.state == "half-open":
            if self.half_open_calls < self.half_open_max_calls:
                self.half_open_calls += 1
                return True
            return False
        
        return False


class AsyncConnectionManager:
    """
    High-performance async WebSocket connection manager.
    Handles connection lifecycle, reconnection, and message routing.
    """
    
    def __init__(
        self,
        engine_host: str = "100.x.x.x",  # Tailscale IP
        engine_port: int = 8765,
        max_reconnect_attempts: int = 10,
        reconnect_delay: float = 1.0,
        ping_interval: float = 30.0,
        connection_timeout: float = 10.0
    ):
        self.engine_url = f"ws://{engine_host}:{engine_port}/ws"
        self.max_reconnect_attempts = max_reconnect_attempts
        self.reconnect_delay = reconnect_delay
        self.ping_interval = ping_interval
        self.connection_timeout = connection_timeout
        
        # Connection state
        self.ws: Optional[WebSocketClientProtocol] = None
        self.state = ConnectionState.DISCONNECTED
        self.reconnect_attempts = 0
        
        # Circuit breaker
        self.circuit_breaker = CircuitBreaker()
        
        # Message handling
        self._handlers: Dict[EngineEvent, Callable[[ProtocolMessage], Awaitable[None]]] = {}
        self._pending_requests: Dict[str, asyncio.Future] = {}
        
        # Background tasks
        self._receive_task: Optional[asyncio.Task] = None
        self._heartbeat_task: Optional[asyncio.Task] = None
        
        # Metrics
        self.messages_sent = 0
        self.messages_received = 0
        self.last_heartbeat: Optional[datetime] = None
    
    def register_handler(
        self, 
        event: EngineEvent, 
        handler: Callable[[ProtocolMessage], Awaitable[None]]
    ):
        """Register a handler for engine events"""
        self._handlers[event] = handler
        logger.debug(f"Registered handler for {event}")
    
    @backoff.on_exception(
        backoff.expo,
        (websockets.exceptions.ConnectionClosed, ConnectionRefusedError, OSError),
        max_tries=5,
        max_time=60
    )
    async def connect(self) -> bool:
        """Establish connection to remote engine"""
        if not self.circuit_breaker.can_execute():
            logger.warning("Circuit breaker is open, connection blocked")
            return False
        
        try:
            self.state = ConnectionState.CONNECTING
            logger.info(f"Connecting to engine at {self.engine_url}")
            
            self.ws = await asyncio.wait_for(
                websockets.connect(
                    self.engine_url,
                    ping_interval=self.ping_interval,
                    ping_timeout=10,
                    close_timeout=5,
                    max_size=50 * 1024 * 1024,  # 50MB max message
                    compression=None  # Disable for speed on fast link
                ),
                timeout=self.connection_timeout
            )
            
            self.state = ConnectionState.CONNECTED
            self.reconnect_attempts = 0
            self.circuit_breaker.record_success()
            
            # Start background tasks
            self._receive_task = asyncio.create_task(self._receive_loop())
            self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
            
            logger.info("Successfully connected to remote engine")
            return True
            
        except Exception as e:
            self.state = ConnectionState.FAILED
            self.circuit_breaker.record_failure()
            logger.error(f"Connection failed: {e}")
            raise
    
    async def disconnect(self):
        """Gracefully disconnect from engine"""
        logger.info("Disconnecting from engine")
        
        # Cancel background tasks
        if self._receive_task:
            self._receive_task.cancel()
            try:
                await self._receive_task
            except asyncio.CancelledError:
                pass
        
        if self._heartbeat_task:
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        
        # Close WebSocket
        if self.ws:
            await self.ws.close()
            self.ws = None
        
        self.state = ConnectionState.DISCONNECTED
    
    async def send(self, message: ProtocolMessage) -> Optional[str]:
        """Send a message to the engine"""
        if self.state != ConnectionState.CONNECTED or not self.ws:
            raise ConnectionError("Not connected to engine")
        
        try:
            payload = message.model_dump_json()
            await self.ws.send(payload)
            self.messages_sent += 1
            logger.debug(f"Sent message: {message.command or message.event}")
            return message.message_id
        except Exception as e:
            logger.error(f"Send failed: {e}")
            await self._handle_connection_error()
            raise
    
    async def send_and_wait(
        self, 
        message: ProtocolMessage, 
        timeout: float = 300.0
    ) -> ProtocolMessage:
        """Send a message and wait for response"""
        future = asyncio.get_event_loop().create_future()
        self._pending_requests[message.message_id] = future
        
        try:
            await self.send(message)
            result = await asyncio.wait_for(future, timeout=timeout)
            return result
        except asyncio.TimeoutError:
            logger.error(f"Request timed out: {message.message_id}")
            raise
        finally:
            self._pending_requests.pop(message.message_id, None)
    
    async def submit_task(self, request: TaskRequest) -> str:
        """Submit a task to the engine"""
        message = ProtocolMessage(
            command=EngineCommand.SUBMIT_TASK,
            task_request=request,
            correlation_id=request.task_id
        )
        await self.send(message)
        return request.task_id
    
    async def cancel_task(self, task_id: str):
        """Cancel a running task"""
        message = ProtocolMessage(
            command=EngineCommand.CANCEL_TASK,
            task_id=task_id
        )
        await self.send(message)
    
    async def spin_up_team(self, config: TeamConfig) -> str:
        """Request team spin-up"""
        message = ProtocolMessage(
            command=EngineCommand.SPIN_UP_TEAM,
            team_config=config
        )
        response = await self.send_and_wait(message, timeout=60.0)
        return response.team_config.team_id if response.team_config else ""
    
    async def _receive_loop(self):
        """Background task to receive messages"""
        while self.state == ConnectionState.CONNECTED and self.ws:
            try:
                raw = await self.ws.recv()
                message = ProtocolMessage.model_validate_json(raw)
                self.messages_received += 1
                await self._handle_message(message)
            except websockets.exceptions.ConnectionClosed:
                logger.warning("Connection closed by server")
                await self._handle_connection_error()
                break
            except Exception as e:
                logger.error(f"Receive error: {e}")
    
    async def _handle_message(self, message: ProtocolMessage):
        """Route incoming message to appropriate handler"""
        # Check for pending request response
        if message.correlation_id and message.correlation_id in self._pending_requests:
            future = self._pending_requests[message.correlation_id]
            if not future.done():
                future.set_result(message)
            return
        
        # Route to event handler
        if message.event and message.event in self._handlers:
            try:
                await self._handlers[message.event](message)
            except Exception as e:
                logger.error(f"Handler error for {message.event}: {e}")
        else:
            logger.debug(f"Unhandled message: {message.event}")
    
    async def _heartbeat_loop(self):
        """Background heartbeat to keep connection alive"""
        while self.state == ConnectionState.CONNECTED:
            try:
                message = ProtocolMessage(command=EngineCommand.PING)
                await self.send(message)
                self.last_heartbeat = datetime.utcnow()
                await asyncio.sleep(self.ping_interval)
            except Exception as e:
                logger.error(f"Heartbeat failed: {e}")
                break
    
    async def _handle_connection_error(self):
        """Handle connection errors and trigger reconnection"""
        if self.state == ConnectionState.RECONNECTING:
            return
        
        self.state = ConnectionState.RECONNECTING
        self.reconnect_attempts += 1
        
        if self.reconnect_attempts > self.max_reconnect_attempts:
            self.state = ConnectionState.FAILED
            logger.error("Max reconnection attempts reached")
            return
        
        delay = self.reconnect_delay * (2 ** min(self.reconnect_attempts, 5))
        logger.info(f"Reconnecting in {delay}s (attempt {self.reconnect_attempts})")
        await asyncio.sleep(delay)
        
        try:
            await self.connect()
        except Exception as e:
            logger.error(f"Reconnection failed: {e}")
    
    @asynccontextmanager
    async def session(self):
        """Context manager for connection lifecycle"""
        await self.connect()
        try:
            yield self
        finally:
            await self.disconnect()
    
    @property
    def is_connected(self) -> bool:
        return self.state == ConnectionState.CONNECTED and self.ws is not None
