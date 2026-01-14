"""
Team Orchestrator
=================
Manages multi-agent teams, coordinates work distribution, 
handles debate/consensus workflows, and synthesizes results.
"""

import asyncio
import logging
from typing import Optional, Dict, List, Any
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
import uuid

import sys
sys.path.insert(0, '/Users/alex/Projects/ai-offload-engine')
from shared.models import (
    TeamConfig, TeamType, AgentConfig, AgentRole, AgentProvider,
    AgentMessage, ReviewResult, TaskRequest, TaskResult, TaskStatus
)
from remote_engine.src.agents.pool_manager import AgentPoolManager, Agent

logger = logging.getLogger(__name__)


class TeamState(str, Enum):
    INITIALIZING = "initializing"
    READY = "ready"
    WORKING = "working"
    DEBATING = "debating"
    REVIEWING = "reviewing"
    IDLE = "idle"
    DISSOLVED = "dissolved"



@dataclass
class TeamComposition:
    """Defines agent roles for different team types"""
    
    CODE_REVIEW_TEAM = [
        (AgentRole.SENIOR_ENGINEER, AgentProvider.CLAUDE_SONNET),
        (AgentRole.SECURITY_ANALYST, AgentProvider.DEEPINFRA_QWEN3),
        (AgentRole.CODE_REVIEWER, AgentProvider.DEEPINFRA_LLAMA),
        (AgentRole.QC_LEAD, AgentProvider.CLAUDE_SONNET),
        (AgentRole.ARCHITECT, AgentProvider.DEEPINFRA_QWEN3),
    ]
    
    RESEARCH_SYNTHESIS = [
        (AgentRole.RESEARCH_LEAD, AgentProvider.CLAUDE_SONNET),
        (AgentRole.RESEARCH_LEAD, AgentProvider.DEEPINFRA_QWEN3),
        (AgentRole.ARCHITECT, AgentProvider.PERPLEXITY_SONAR),
        (AgentRole.DOCUMENTATION_SPECIALIST, AgentProvider.DEEPINFRA_LLAMA),
        (AgentRole.QC_LEAD, AgentProvider.CLAUDE_SONNET),
        (AgentRole.SENIOR_ENGINEER, AgentProvider.DEEPINFRA_QWEN3),
    ]
    
    PROJECT_DEVELOPMENT = [
        (AgentRole.PROJECT_MANAGER, AgentProvider.CLAUDE_SONNET),
        (AgentRole.TECH_LEAD, AgentProvider.CLAUDE_SONNET),
        (AgentRole.ARCHITECT, AgentProvider.DEEPINFRA_QWEN3),
        (AgentRole.SENIOR_ENGINEER, AgentProvider.DEEPINFRA_LLAMA),
        (AgentRole.SENIOR_ENGINEER, AgentProvider.DEEPINFRA_QWEN3),
        (AgentRole.BACKEND_SPECIALIST, AgentProvider.DEEPINFRA_LLAMA),
        (AgentRole.CODE_REVIEWER, AgentProvider.CLAUDE_SONNET),
        (AgentRole.QC_LEAD, AgentProvider.DEEPINFRA_QWEN3),
    ]
    
    @classmethod
    def get_composition(cls, team_type: TeamType, size: int) -> List[tuple]:
        compositions = {
            TeamType.CODE_REVIEW_TEAM: cls.CODE_REVIEW_TEAM,
            TeamType.RESEARCH_SYNTHESIS: cls.RESEARCH_SYNTHESIS,
            TeamType.PROJECT_DEVELOPMENT: cls.PROJECT_DEVELOPMENT,
            TeamType.ARCHITECTURE_REVIEW: cls.CODE_REVIEW_TEAM,
        }
        comp = compositions.get(team_type, cls.CODE_REVIEW_TEAM)
        # Extend or truncate to match size
        while len(comp) < size:
            comp = comp + comp
        return comp[:size]


@dataclass
class ManagedTeam:
    """A team of agents working together"""
    team_id: str
    config: TeamConfig
    agents: List[Agent] = field(default_factory=list)
    state: TeamState = TeamState.INITIALIZING
    messages: List[AgentMessage] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.utcnow)
    current_task: Optional[str] = None



class TeamOrchestrator:
    """
    Orchestrates multi-agent teams for complex tasks.
    Handles team creation, work distribution, debate, and synthesis.
    """
    
    def __init__(self, pool_manager: AgentPoolManager):
        self.pool_manager = pool_manager
        self.teams: Dict[str, ManagedTeam] = {}
        self._lock = asyncio.Lock()
    
    async def create_team(self, config: TeamConfig) -> TeamConfig:
        """Create a new team with specified composition"""
        team_id = config.team_id or str(uuid.uuid4())[:12]
        config.team_id = team_id
        
        composition = TeamComposition.get_composition(
            config.team_type,
            min(config.max_agents, 12)
        )
        
        team = ManagedTeam(team_id=team_id, config=config)
        
        # Create agents based on composition
        for role, provider in composition:
            agent = await self.pool_manager.create_agent(
                role=role,
                provider=provider
            )
            team.agents.append(agent)
            config.agents.append(agent.config)
        
        team.state = TeamState.READY
        
        async with self._lock:
            self.teams[team_id] = team
        
        logger.info(f"Created team {team_id} with {len(team.agents)} agents")
        return config
    
    async def dissolve_team(self, team_id: str):
        """Dissolve a team and release agents"""
        async with self._lock:
            team = self.teams.pop(team_id, None)
        
        if team:
            team.state = TeamState.DISSOLVED
            for agent in team.agents:
                await self.pool_manager.terminate_agent(agent.agent_id)
            logger.info(f"Dissolved team {team_id}")
    
    async def dissolve_all_teams(self):
        """Dissolve all active teams"""
        team_ids = list(self.teams.keys())
        for team_id in team_ids:
            await self.dissolve_team(team_id)
    

    async def execute_team_task(
        self,
        team_id: str,
        task_prompt: str,
        context: Optional[str] = None,
        debate_rounds: int = 2
    ) -> Dict[str, Any]:
        """Execute a task using the team"""
        team = self.teams.get(team_id)
        if not team:
            raise ValueError(f"Team not found: {team_id}")
        
        team.state = TeamState.WORKING
        team.current_task = task_prompt
        
        # Phase 1: Parallel initial responses
        initial_responses = await self._gather_responses(team, task_prompt, context)
        
        # Phase 2: Debate rounds (if multiple agents)
        if len(team.agents) > 1 and debate_rounds > 0:
            team.state = TeamState.DEBATING
            debate_result = await self._run_debate(team, initial_responses, debate_rounds)
        else:
            debate_result = initial_responses
        
        # Phase 3: Review and synthesis
        team.state = TeamState.REVIEWING
        final_result = await self._synthesize_results(team, debate_result)
        
        team.state = TeamState.IDLE
        team.current_task = None
        
        return final_result
    
    async def _gather_responses(
        self,
        team: ManagedTeam,
        prompt: str,
        context: Optional[str]
    ) -> List[AgentMessage]:
        """Gather parallel responses from all agents"""
        tasks = []
        for agent in team.agents:
            task = self.pool_manager.execute_agent_task(
                agent=agent,
                task_prompt=prompt,
                context=context
            )
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        messages = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Agent {team.agents[i].agent_id} failed: {result}")
                continue
            
            messages.append(AgentMessage(
                agent_id=team.agents[i].agent_id,
                role=team.agents[i].config.role,
                content=result["content"],
                confidence=0.8
            ))
        
        team.messages.extend(messages)
        return messages
    

    async def _run_debate(
        self,
        team: ManagedTeam,
        initial_responses: List[AgentMessage],
        rounds: int
    ) -> List[AgentMessage]:
        """Run debate rounds between agents"""
        current_responses = initial_responses
        
        for round_num in range(rounds):
            logger.debug(f"Team {team.team_id} debate round {round_num + 1}")
            
            # Build debate context
            debate_context = "Previous responses from team:\n\n"
            for msg in current_responses:
                debate_context += f"[{msg.role.value}]: {msg.content[:500]}...\n\n"
            
            debate_prompt = f"""
Round {round_num + 1} of team discussion.

Review other team members' responses and either:
1. Agree and build upon their points
2. Respectfully challenge and provide alternatives
3. Synthesize complementary viewpoints

Focus on reaching consensus while maintaining technical rigor.
"""
            
            # Get updated responses
            updated = await self._gather_responses(team, debate_prompt, debate_context)
            current_responses = updated
        
        return current_responses
    
    async def _synthesize_results(
        self,
        team: ManagedTeam,
        debate_results: List[AgentMessage]
    ) -> Dict[str, Any]:
        """Synthesize final result from debate"""
        # Find QC Lead or senior agent for synthesis
        synthesizer = None
        for agent in team.agents:
            if agent.config.role in [AgentRole.QC_LEAD, AgentRole.TECH_LEAD, AgentRole.PROJECT_MANAGER]:
                synthesizer = agent
                break
        
        if not synthesizer:
            synthesizer = team.agents[0]
        
        synthesis_context = "Team discussion results:\n\n"
        for msg in debate_results:
            synthesis_context += f"[{msg.role.value}] (confidence: {msg.confidence:.2f}):\n{msg.content}\n\n"
        
        synthesis_prompt = """
Synthesize the team's discussion into a final, cohesive response.
Include:
1. Key consensus points
2. Actionable recommendations
3. Any unresolved concerns
4. Quality assessment

Provide a comprehensive but concise final output.
"""
        
        result = await self.pool_manager.execute_agent_task(
            agent=synthesizer,
            task_prompt=synthesis_prompt,
            context=synthesis_context,
            max_tokens=8192
        )
        
        return {
            "synthesis": result["content"],
            "agent_count": len(team.agents),
            "message_count": len(team.messages),
            "synthesizer": synthesizer.agent_id,
            "debate_rounds": team.config.debate_rounds
        }
    

    async def execute_code_review(
        self,
        team_id: str,
        code: str,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """Execute specialized code review workflow"""
        team = self.teams.get(team_id)
        if not team:
            raise ValueError(f"Team not found: {team_id}")
        
        team.state = TeamState.REVIEWING
        
        reviews: List[ReviewResult] = []
        
        for agent in team.agents:
            review_prompt = f"""
Review the following code from your perspective as a {agent.config.role.value}:

```
{code}
```

Provide:
1. Issues found (bugs, security, performance)
2. Suggestions for improvement
3. Overall assessment score (0.0-1.0)
4. Approval status (approve/request_changes)

Format as structured review.
"""
            try:
                result = await self.pool_manager.execute_agent_task(
                    agent=agent,
                    task_prompt=review_prompt,
                    context=context
                )
                
                # Parse review (simplified)
                content = result["content"]
                approved = "approve" in content.lower() and "request_changes" not in content.lower()
                score = 0.8 if approved else 0.5
                
                reviews.append(ReviewResult(
                    reviewer_id=agent.agent_id,
                    reviewer_role=agent.config.role,
                    approved=approved,
                    score=score,
                    comments=content
                ))
            except Exception as e:
                logger.error(f"Review failed for {agent.agent_id}: {e}")
        
        # Calculate consensus
        approved_count = sum(1 for r in reviews if r.approved)
        consensus_met = approved_count / len(reviews) >= team.config.consensus_threshold
        
        team.state = TeamState.IDLE
        
        return {
            "reviews": [r.model_dump() for r in reviews],
            "consensus_met": consensus_met,
            "approval_rate": approved_count / len(reviews) if reviews else 0,
            "reviewer_count": len(reviews)
        }
    
    def get_team_status(self, team_id: str) -> Dict[str, Any]:
        """Get team status"""
        team = self.teams.get(team_id)
        if not team:
            return {"error": "Team not found"}
        
        return {
            "team_id": team_id,
            "state": team.state.value,
            "agent_count": len(team.agents),
            "message_count": len(team.messages),
            "current_task": team.current_task,
            "created_at": team.created_at.isoformat()
        }
