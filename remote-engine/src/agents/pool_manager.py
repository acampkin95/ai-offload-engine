"""
Agent Pool Manager
==================
Manages pools of agents from different providers (DeepInfra, Claude, Perplexity)
Handles agent lifecycle, task assignment, and provider-specific API calls.
"""

import asyncio
import logging
from typing import Optional, Dict, List, Any, Set
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from enum import Enum
import httpx
import os
import uuid

import sys
sys.path.insert(0, '/Users/alex/Projects/ai-offload-engine')
from shared.models import AgentProvider, AgentRole, AgentConfig, AgentMessage

logger = logging.getLogger(__name__)


class AgentState(str, Enum):
    IDLE = "idle"
    BUSY = "busy"
    ERROR = "error"
    TERMINATED = "terminated"


@dataclass
class ProviderConfig:
    """Configuration for an AI provider"""
    name: str
    base_url: str
    api_key: str
    models: Dict[str, str]
    rate_limit: int = 60
    timeout: float = 120.0
    max_retries: int = 3


@dataclass
class Agent:
    """Represents a single agent instance"""
    agent_id: str
    config: AgentConfig
    state: AgentState = AgentState.IDLE
    current_task: Optional[str] = None
    messages: List[AgentMessage] = field(default_factory=list)
    total_tokens: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
    last_active: datetime = field(default_factory=datetime.utcnow)
    error_count: int = 0




class ProviderClient:
    """HTTP client for a specific AI provider"""
    
    def __init__(self, config: ProviderConfig):
        self.config = config
        self.client = httpx.AsyncClient(
            base_url=config.base_url,
            timeout=config.timeout,
            headers=self._get_headers()
        )
        self._request_times: List[datetime] = []
        self._lock = asyncio.Lock()
    
    def _get_headers(self) -> Dict[str, str]:
        if "anthropic" in self.config.base_url:
            return {
                "x-api-key": self.config.api_key,
                "anthropic-version": "2024-01-01",
                "Content-Type": "application/json"
            }
        elif "deepinfra" in self.config.base_url:
            return {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json"
            }
        elif "perplexity" in self.config.base_url:
            return {
                "Authorization": f"Bearer {self.config.api_key}",
                "Content-Type": "application/json"
            }
        return {"Authorization": f"Bearer {self.config.api_key}"}
    
    async def complete(
        self,
        model: str,
        messages: List[Dict[str, str]],
        system: Optional[str] = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        stream: bool = False
    ) -> Dict[str, Any]:
        """Execute a completion request"""
        await self._check_rate_limit()
        
        if "anthropic" in self.config.base_url:
            return await self._anthropic_complete(model, messages, system, max_tokens, temperature)
        else:
            return await self._openai_complete(model, messages, system, max_tokens, temperature)
    
    async def _anthropic_complete(
        self, model: str, messages: List[Dict], system: Optional[str],
        max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        """Anthropic-specific completion"""
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages
        }
        if system:
            payload["system"] = system
        
        for attempt in range(self.config.max_retries):
            try:
                response = await self.client.post("/v1/messages", json=payload)
                response.raise_for_status()
                data = response.json()
                return {
                    "content": data["content"][0]["text"],
                    "tokens": data.get("usage", {}).get("output_tokens", 0),
                    "model": model
                }
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise
        raise Exception(f"Max retries exceeded for {model}")
    

    async def _openai_complete(
        self, model: str, messages: List[Dict], system: Optional[str],
        max_tokens: int, temperature: float
    ) -> Dict[str, Any]:
        """OpenAI-compatible completion (DeepInfra, Perplexity)"""
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.extend(messages)
        
        payload = {
            "model": model,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature
        }
        
        for attempt in range(self.config.max_retries):
            try:
                response = await self.client.post("/v1/chat/completions", json=payload)
                response.raise_for_status()
                data = response.json()
                return {
                    "content": data["choices"][0]["message"]["content"],
                    "tokens": data.get("usage", {}).get("completion_tokens", 0),
                    "model": model
                }
            except httpx.HTTPStatusError as e:
                if e.response.status_code == 429:
                    await asyncio.sleep(2 ** attempt)
                    continue
                raise
        raise Exception(f"Max retries exceeded for {model}")
    
    async def _check_rate_limit(self):
        """Enforce rate limiting"""
        async with self._lock:
            now = datetime.utcnow()
            cutoff = now - timedelta(minutes=1)
            self._request_times = [t for t in self._request_times if t > cutoff]
            
            if len(self._request_times) >= self.config.rate_limit:
                wait = (self._request_times[0] + timedelta(minutes=1) - now).total_seconds()
                if wait > 0:
                    logger.debug(f"Rate limit hit, waiting {wait:.1f}s")
                    await asyncio.sleep(wait)
            self._request_times.append(now)
    
    async def close(self):
        await self.client.aclose()



class AgentPoolManager:
    """
    Manages pools of agents across multiple providers.
    Handles agent lifecycle, task routing, and load balancing.
    """
    
    # Default provider configurations
    DEFAULT_PROVIDERS = {
        AgentProvider.CLAUDE_OPUS: ProviderConfig(
            name="claude_opus",
            base_url="https://api.anthropic.com",
            api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            models={"default": "claude-opus-4-20250514"},
            rate_limit=50,
            timeout=180.0
        ),
        AgentProvider.CLAUDE_SONNET: ProviderConfig(
            name="claude_sonnet",
            base_url="https://api.anthropic.com",
            api_key=os.getenv("ANTHROPIC_API_KEY", ""),
            models={"default": "claude-sonnet-4-20250514"},
            rate_limit=100,
            timeout=120.0
        ),
        AgentProvider.DEEPINFRA_QWEN3: ProviderConfig(
            name="deepinfra_qwen",
            base_url="https://api.deepinfra.com",
            api_key=os.getenv("DEEPINFRA_API_KEY", ""),
            models={
                "default": "Qwen/Qwen3-235B-A22B",
                "thinking": "Qwen/QwQ-32B"
            },
            rate_limit=200,
            timeout=120.0
        ),
        AgentProvider.DEEPINFRA_LLAMA: ProviderConfig(
            name="deepinfra_llama",
            base_url="https://api.deepinfra.com",
            api_key=os.getenv("DEEPINFRA_API_KEY", ""),
            models={
                "default": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
                "large": "meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
            },
            rate_limit=200,
            timeout=120.0
        ),
        AgentProvider.PERPLEXITY_SONAR: ProviderConfig(
            name="perplexity_sonar",
            base_url="https://api.perplexity.ai",
            api_key=os.getenv("PERPLEXITY_API_KEY", ""),
            models={
                "default": "sonar-pro",
                "reasoning": "sonar-reasoning-pro"
            },
            rate_limit=50,
            timeout=60.0
        ),
        AgentProvider.PERPLEXITY_DEEP: ProviderConfig(
            name="perplexity_deep",
            base_url="https://api.perplexity.ai",
            api_key=os.getenv("PERPLEXITY_API_KEY", ""),
            models={"default": "sonar-deep-research"},
            rate_limit=10,
            timeout=300.0
        )
    }
    

    # Role-specific system prompts
    ROLE_PROMPTS = {
        AgentRole.PROJECT_MANAGER: """You are a Senior Project Manager coordinating development teams.
Focus on task breakdown, timeline management, and clear deliverables.""",
        
        AgentRole.TECH_LEAD: """You are a Technical Lead guiding implementation decisions.
Focus on architecture, code quality, and technical feasibility.""",
        
        AgentRole.ARCHITECT: """You are a Software Architect designing system structures.
Focus on scalability, maintainability, and integration patterns.""",
        
        AgentRole.SENIOR_ENGINEER: """You are a Senior Software Engineer implementing solutions.
Write clean, efficient, well-documented code.""",
        
        AgentRole.CODE_REVIEWER: """You are a Code Reviewer ensuring quality standards.
Focus on bugs, security issues, and best practices.""",
        
        AgentRole.SECURITY_ANALYST: """You are a Security Analyst identifying vulnerabilities.
Focus on authentication, data protection, and attack vectors.""",
        
        AgentRole.QC_LEAD: """You are a QC Lead validating deliverables.
Focus on completeness, correctness, and quality gates.""",
        
        AgentRole.RESEARCH_LEAD: """You are a Research Lead synthesizing information.
Focus on comprehensive analysis and actionable insights.""",
    }
    
    def __init__(self, custom_providers: Optional[Dict[AgentProvider, ProviderConfig]] = None):
        self.providers: Dict[AgentProvider, ProviderConfig] = {
            **self.DEFAULT_PROVIDERS,
            **(custom_providers or {})
        }
        self.clients: Dict[AgentProvider, ProviderClient] = {}
        self.agents: Dict[str, Agent] = {}
        self.agent_pools: Dict[AgentProvider, Set[str]] = {p: set() for p in AgentProvider}
        self._lock = asyncio.Lock()
        self._initialized = False
    
    async def initialize(self):
        """Initialize provider clients"""
        if self._initialized:
            return
        
        for provider, config in self.providers.items():
            if config.api_key:
                self.clients[provider] = ProviderClient(config)
                logger.info(f"Initialized provider: {provider.value}")
        
        self._initialized = True
    
    async def shutdown(self):
        """Shutdown all clients and agents"""
        for client in self.clients.values():
            await client.close()
        self.agents.clear()
        self.agent_pools = {p: set() for p in AgentProvider}
        self._initialized = False
    

    async def create_agent(
        self,
        role: AgentRole,
        provider: AgentProvider,
        model_variant: str = "default",
        system_prompt: Optional[str] = None,
        temperature: float = 0.7
    ) -> Agent:
        """Create a new agent instance"""
        agent_id = str(uuid.uuid4())[:12]
        
        config = AgentConfig(
            agent_id=agent_id,
            role=role,
            provider=provider,
            system_prompt=system_prompt or self.ROLE_PROMPTS.get(role, ""),
            temperature=temperature,
            model_override=self.providers[provider].models.get(model_variant)
        )
        
        agent = Agent(agent_id=agent_id, config=config)
        
        async with self._lock:
            self.agents[agent_id] = agent
            self.agent_pools[provider].add(agent_id)
        
        logger.info(f"Created agent {agent_id} ({role.value}) on {provider.value}")
        return agent
    
    async def get_idle_agent(self, provider: AgentProvider) -> Optional[Agent]:
        """Get an idle agent from the pool"""
        async with self._lock:
            for agent_id in self.agent_pools[provider]:
                agent = self.agents.get(agent_id)
                if agent and agent.state == AgentState.IDLE:
                    return agent
        return None
    
    async def execute_agent_task(
        self,
        agent: Agent,
        task_prompt: str,
        context: Optional[str] = None,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """Execute a task using an agent"""
        if agent.config.provider not in self.clients:
            raise ValueError(f"No client for provider: {agent.config.provider}")
        
        client = self.clients[agent.config.provider]
        agent.state = AgentState.BUSY
        agent.last_active = datetime.utcnow()
        
        try:
            messages = []
            if context:
                messages.append({"role": "user", "content": f"Context:\n{context}"})
                messages.append({"role": "assistant", "content": "I understand the context."})
            messages.append({"role": "user", "content": task_prompt})
            
            model = agent.config.model_override or self.providers[agent.config.provider].models["default"]
            
            result = await client.complete(
                model=model,
                messages=messages,
                system=agent.config.system_prompt,
                max_tokens=max_tokens,
                temperature=agent.config.temperature
            )
            
            agent.total_tokens += result.get("tokens", 0)
            agent.messages.append(AgentMessage(
                agent_id=agent.agent_id,
                role=agent.config.role,
                content=result["content"],
                confidence=0.9
            ))
            
            agent.state = AgentState.IDLE
            return result
            
        except Exception as e:
            agent.state = AgentState.ERROR
            agent.error_count += 1
            logger.error(f"Agent {agent.agent_id} error: {e}")
            raise
    

    async def terminate_agent(self, agent_id: str):
        """Terminate an agent"""
        async with self._lock:
            if agent_id in self.agents:
                agent = self.agents[agent_id]
                agent.state = AgentState.TERMINATED
                self.agent_pools[agent.config.provider].discard(agent_id)
                del self.agents[agent_id]
                logger.info(f"Terminated agent {agent_id}")
    
    async def scale_pool(self, provider: AgentProvider, target_size: int, role: AgentRole):
        """Scale agent pool to target size"""
        current_size = len(self.agent_pools[provider])
        
        if target_size > current_size:
            for _ in range(target_size - current_size):
                await self.create_agent(role=role, provider=provider)
        elif target_size < current_size:
            to_remove = current_size - target_size
            removed = 0
            for agent_id in list(self.agent_pools[provider]):
                if removed >= to_remove:
                    break
                agent = self.agents.get(agent_id)
                if agent and agent.state == AgentState.IDLE:
                    await self.terminate_agent(agent_id)
                    removed += 1
    
    def get_pool_stats(self) -> Dict[str, Any]:
        """Get statistics about agent pools"""
        stats = {}
        for provider in AgentProvider:
            pool = self.agent_pools[provider]
            idle = sum(1 for aid in pool if self.agents.get(aid, Agent(agent_id="", config=None)).state == AgentState.IDLE)
            busy = sum(1 for aid in pool if self.agents.get(aid, Agent(agent_id="", config=None)).state == AgentState.BUSY)
            stats[provider.value] = {
                "total": len(pool),
                "idle": idle,
                "busy": busy,
                "errors": sum(self.agents.get(aid, Agent(agent_id="", config=None)).error_count for aid in pool)
            }
        return stats


# Singleton instance
_pool_manager: Optional[AgentPoolManager] = None

async def get_pool_manager() -> AgentPoolManager:
    """Get the global pool manager instance"""
    global _pool_manager
    if _pool_manager is None:
        _pool_manager = AgentPoolManager()
        await _pool_manager.initialize()
    return _pool_manager
