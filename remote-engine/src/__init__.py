"""
AI Offload Engine - Remote Engine Package
==========================================
Multi-agent engine for distributed AI task execution.
"""

from remote_engine.src.engine_server import RemoteEngine, app

__all__ = ["RemoteEngine", "app"]
__version__ = "1.0.0"
