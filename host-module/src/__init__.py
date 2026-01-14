"""
AI Offload Engine - Host Module
===============================
Lightweight on-host module for offloading AI tasks to remote engine.
"""

from host_module.src.offload_module import (
    DynamicOffloadModule,
    OffloadModuleConfig,
    OFFLOAD_COMMANDS,
    handle_command
)

__all__ = [
    "DynamicOffloadModule",
    "OffloadModuleConfig",
    "OFFLOAD_COMMANDS",
    "handle_command"
]
