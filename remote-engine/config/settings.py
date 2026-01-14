"""
Remote Engine Configuration
===========================
Centralized configuration for the AI Multi-Agent Engine.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ProviderSettings:
    """Settings for an AI provider."""
    
    name: str
    base_url: str
    api_key: str
    models: Dict[str, str]
    rate_limit: int = 60
    timeout: float = 120.0
    max_retries: int = 3
    enabled: bool = True
    
    def __post_init__(self) -> None:
        """Disable provider if no API key."""
        if not self.api_key:
            self.enabled = False


@dataclass
class EngineSettings:
    """Settings for the Remote Engine."""
    
    # Server
    host: str = field(default_factory=lambda: os.getenv("ENGINE_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(os.getenv("ENGINE_PORT", "8765")))
    
    # Workers
    num_workers: int = field(default_factory=lambda: int(os.getenv("NUM_WORKERS", "3")))
    
    # Teams
    max_teams: int = 2
    min_team_size: int = 8
    max_team_size: int = 12
    
    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    
    # Providers
    providers: Dict[str, ProviderSettings] = field(default_factory=dict)
    
    def __post_init__(self) -> None:
        """Initialize provider settings."""
        if not self.providers:
            self.providers = self._default_providers()
    
    @staticmethod
    def _default_providers() -> Dict[str, ProviderSettings]:
        """Create default provider configurations."""
        return {
            "claude_opus": ProviderSettings(
                name="claude_opus",
                base_url="https://api.anthropic.com",
                api_key=os.getenv("ANTHROPIC_API_KEY", ""),
                models={"default": "claude-opus-4-20250514"},
                rate_limit=50,
                timeout=180.0,
            ),
            "claude_sonnet": ProviderSettings(
                name="claude_sonnet",
                base_url="https://api.anthropic.com",
                api_key=os.getenv("ANTHROPIC_API_KEY", ""),
                models={"default": "claude-sonnet-4-20250514"},
                rate_limit=100,
                timeout=120.0,
            ),
            "deepinfra_qwen": ProviderSettings(
                name="deepinfra_qwen",
                base_url="https://api.deepinfra.com",
                api_key=os.getenv("DEEPINFRA_API_KEY", ""),
                models={
                    "default": "Qwen/Qwen3-235B-A22B",
                    "thinking": "Qwen/QwQ-32B",
                },
                rate_limit=200,
                timeout=120.0,
            ),
            "deepinfra_llama": ProviderSettings(
                name="deepinfra_llama",
                base_url="https://api.deepinfra.com",
                api_key=os.getenv("DEEPINFRA_API_KEY", ""),
                models={
                    "default": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
                    "large": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8",
                },
                rate_limit=200,
                timeout=120.0,
            ),
            "perplexity_sonar": ProviderSettings(
                name="perplexity_sonar",
                base_url="https://api.perplexity.ai",
                api_key=os.getenv("PERPLEXITY_API_KEY", ""),
                models={
                    "default": "sonar-pro",
                    "reasoning": "sonar-reasoning-pro",
                },
                rate_limit=50,
                timeout=60.0,
            ),
            "perplexity_deep": ProviderSettings(
                name="perplexity_deep",
                base_url="https://api.perplexity.ai",
                api_key=os.getenv("PERPLEXITY_API_KEY", ""),
                models={"default": "sonar-deep-research"},
                rate_limit=10,
                timeout=300.0,
            ),
        }
    
    @classmethod
    def from_env(cls) -> EngineSettings:
        """Create settings from environment variables."""
        return cls()
    
    def get_enabled_providers(self) -> List[str]:
        """Get list of enabled provider names."""
        return [name for name, p in self.providers.items() if p.enabled]


# Global settings instance
settings = EngineSettings.from_env()
