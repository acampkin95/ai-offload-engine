"""
Host Module Core Components
===========================
Connection management, task routing, and delegation.
"""

from host_module.src.core.connection import AsyncConnectionManager, CircuitBreaker
from host_module.src.core.task_router import TaskQueueManager, TaskRouter
from host_module.src.core.delegation_manager import (
    SonnetDelegationManager,
    DelegationStrategy,
    ManagedProject,
    ProjectPhase,
)

__all__ = [
    "AsyncConnectionManager",
    "CircuitBreaker",
    "TaskQueueManager",
    "TaskRouter",
    "SonnetDelegationManager",
    "DelegationStrategy",
    "ManagedProject",
    "ProjectPhase",
]
