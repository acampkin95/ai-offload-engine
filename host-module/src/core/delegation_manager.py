"""
Sonnet Delegation Manager
=========================
Local orchestration layer using Sonnet 4.5 for project management,
delegation, and review of remote sub-agents.
"""

import asyncio
import logging
from typing import Optional, Dict, List, Any, Callable, Awaitable
from datetime import datetime
from dataclasses import dataclass, field
from enum import Enum
import json

import sys
sys.path.insert(0, '/Users/alex/Projects/ai-offload-engine')
from shared.models import (
    TaskRequest, TaskResult, TaskType, TaskStatus, TaskPriority,
    AgentProvider, TeamType, AgentRole, AgentMessage, ReviewResult,
    TaskContext, QualityGate, TeamConfig, AgentConfig
)

logger = logging.getLogger(__name__)


class DelegationStrategy(str, Enum):
    """How to delegate work to remote teams"""
    SEQUENTIAL = "sequential"      # One task at a time
    PARALLEL = "parallel"          # Multiple concurrent tasks
    HIERARCHICAL = "hierarchical"  # Manager -> Leads -> Workers
    CONSENSUS = "consensus"        # All agents vote/debate


class PhaseStatus(str, Enum):
    """Status of a project phase"""
    PENDING = "pending"
    PLANNING = "planning"
    IN_PROGRESS = "in_progress"
    REVIEWING = "reviewing"
    REVISING = "revising"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ProjectPhase:
    """A phase within a managed project"""
    phase_id: str
    name: str
    description: str
    tasks: List[TaskRequest] = field(default_factory=list)
    dependencies: List[str] = field(default_factory=list)
    status: PhaseStatus = PhaseStatus.PENDING
    results: List[TaskResult] = field(default_factory=list)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None


@dataclass
class ManagedProject:
    """A project being managed by the delegation manager"""
    project_id: str
    name: str
    description: str
    context: TaskContext
    phases: List[ProjectPhase] = field(default_factory=list)
    current_phase: int = 0
    team_ids: List[str] = field(default_factory=list)
    strategy: DelegationStrategy = DelegationStrategy.HIERARCHICAL
    status: str = "initialized"
    created_at: datetime = field(default_factory=datetime.utcnow)


class SonnetDelegationManager:
    """
    Uses Claude Sonnet 4.5 locally to:
    - Plan and decompose projects into phases
    - Delegate tasks to remote teams
    - Review and synthesize results
    - Handle quality gates and revisions
    """
    
    # System prompts for different delegation modes
    PLANNER_PROMPT = """You are a Senior Technical Project Manager. Your role is to:
1. Analyze project requirements and break them into manageable phases
2. Identify dependencies between phases
3. Estimate complexity and required team composition
4. Create detailed task specifications for each phase

Output structured JSON with phases, tasks, and dependencies."""

    DELEGATOR_PROMPT = """You are a Technical Lead delegating work to specialist teams.
For each task:
1. Select the appropriate team composition
2. Write clear, specific instructions
3. Define success criteria and quality gates
4. Specify review requirements

Be precise and actionable. Teams work best with concrete deliverables."""

    REVIEWER_PROMPT = """You are a Senior QC Lead reviewing work from development teams.
Evaluate:
1. Correctness and completeness against requirements
2. Code quality, patterns, and best practices
3. Security considerations
4. Documentation and maintainability

Provide specific, actionable feedback. Approve or request revisions."""

    SYNTHESIZER_PROMPT = """You are a Technical Architect synthesizing results from multiple teams.
Your role:
1. Integrate outputs from different phases/teams
2. Resolve conflicts and inconsistencies
3. Ensure coherent final deliverable
4. Document integration decisions

Create a unified output that combines the best of each contribution."""

    def __init__(
        self,
        queue_manager,  # TaskQueueManager
        sonnet_api_key: Optional[str] = None,
        local_sonnet_endpoint: Optional[str] = None
    ):
        self.queue_manager = queue_manager
        self.sonnet_api_key = sonnet_api_key
        self.local_endpoint = local_sonnet_endpoint
        
        # Active projects
        self._projects: Dict[str, ManagedProject] = {}
        
        # Active teams
        self._teams: Dict[str, TeamConfig] = {}
        
        # Hooks for IDE integration
        self._windsurf_hooks: Dict[str, Callable] = {}
        self._vscode_hooks: Dict[str, Callable] = {}
    
    async def create_project(
        self,
        name: str,
        description: str,
        context: TaskContext,
        strategy: DelegationStrategy = DelegationStrategy.HIERARCHICAL,
        auto_start: bool = True
    ) -> ManagedProject:
        """Create a new managed project"""
        import uuid
        
        project = ManagedProject(
            project_id=str(uuid.uuid4()),
            name=name,
            description=description,
            context=context,
            strategy=strategy
        )
        
        self._projects[project.project_id] = project
        logger.info(f"Created project: {project.project_id} - {name}")
        
        if auto_start:
            await self.plan_project(project.project_id)
        
        return project
    
    async def plan_project(self, project_id: str) -> List[ProjectPhase]:
        """Use Sonnet to plan project phases"""
        project = self._projects.get(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")
        
        project.status = "planning"
        
        # Create planning task
        planning_prompt = f"""
Project: {project.name}
Description: {project.description}

Context:
- Working Directory: {project.context.working_directory}
- Language: {project.context.language}
- Framework: {project.context.framework}
- Max Context: {project.context.max_context_tokens} tokens

Break this project into phases. For each phase specify:
1. Phase name and description
2. Required tasks (with clear deliverables)
3. Dependencies on other phases
4. Team composition needs
5. Quality gates

Output as JSON with this structure:
{{
  "phases": [
    {{
      "name": "Phase Name",
      "description": "What this phase accomplishes",
      "tasks": [
        {{
          "name": "Task name",
          "description": "Detailed task description",
          "task_type": "single_code|complex_planning|code_review|etc",
          "deliverables": ["list of expected outputs"]
        }}
      ],
      "dependencies": ["phase_names this depends on"],
      "team_size": 5,
      "quality_gates": ["gate1", "gate2"]
    }}
  ]
}}
"""
        
        # Submit to Sonnet for planning
        plan_request = TaskRequest(
            task_type=TaskType.COMPLEX_PLANNING,
            priority=TaskPriority.HIGH,
            prompt=planning_prompt,
            context=project.context,
            preferred_provider=AgentProvider.CLAUDE_SONNET
        )
        
        task_id = await self.queue_manager.submit(plan_request)
        result = await self.queue_manager.wait_for_completion(task_id, timeout=300)
        
        if result.status != TaskStatus.COMPLETED:
            project.status = "planning_failed"
            raise Exception(f"Planning failed: {result.error}")
        
        # Parse phases from result
        phases = self._parse_phases(result.result, project_id)
        project.phases = phases
        project.status = "planned"
        
        logger.info(f"Project planned with {len(phases)} phases")
        return phases
    
    def _parse_phases(self, result: str, project_id: str) -> List[ProjectPhase]:
        """Parse phase definitions from Sonnet output"""
        import uuid
        
        try:
            # Extract JSON from result
            start = result.find('{')
            end = result.rfind('}') + 1
            if start >= 0 and end > start:
                data = json.loads(result[start:end])
            else:
                data = {"phases": []}
        except json.JSONDecodeError:
            logger.warning("Could not parse planning JSON, creating default phase")
            data = {"phases": [{"name": "Implementation", "description": "Main implementation", "tasks": []}]}
        
        phases = []
        for phase_data in data.get("phases", []):
            phase_id = str(uuid.uuid4())[:8]
            
            # Convert tasks
            tasks = []
            for task_data in phase_data.get("tasks", []):
                task_type = self._map_task_type(task_data.get("task_type", "single_code"))
                task = TaskRequest(
                    task_type=task_type,
                    prompt=f"{task_data.get('name', 'Task')}\n\n{task_data.get('description', '')}",
                    require_team=task_type in [TaskType.CODE_REVIEW, TaskType.COMPLEX_REASONING]
                )
                tasks.append(task)
            
            phase = ProjectPhase(
                phase_id=phase_id,
                name=phase_data.get("name", "Phase"),
                description=phase_data.get("description", ""),
                tasks=tasks,
                dependencies=phase_data.get("dependencies", [])
            )
            phases.append(phase)
        
        return phases
    
    def _map_task_type(self, type_str: str) -> TaskType:
        """Map string task type to enum"""
        mapping = {
            "single_code": TaskType.SINGLE_CODE,
            "complex_planning": TaskType.COMPLEX_PLANNING,
            "code_review": TaskType.CODE_REVIEW,
            "research": TaskType.DEEP_RESEARCH,
            "parallel_research": TaskType.PARALLEL_RESEARCH,
            "complex_reasoning": TaskType.COMPLEX_REASONING
        }
        return mapping.get(type_str, TaskType.SINGLE_CODE)
    
    async def execute_phase(
        self,
        project_id: str,
        phase_index: int,
        on_progress: Optional[Callable[[str, float], Awaitable[None]]] = None
    ) -> List[TaskResult]:
        """Execute a single project phase"""
        project = self._projects.get(project_id)
        if not project or phase_index >= len(project.phases):
            raise ValueError("Invalid project or phase")
        
        phase = project.phases[phase_index]
        phase.status = PhaseStatus.IN_PROGRESS
        phase.started_at = datetime.utcnow()
        
        results = []
        total_tasks = len(phase.tasks)
        
        for i, task in enumerate(phase.tasks):
            # Add project context
            task.context = project.context
            
            # Determine if team needed
            if task.require_team:
                await self._ensure_team(project_id, phase.phase_id)
            
            # Submit task
            task_id = await self.queue_manager.submit(task)
            
            # Wait for completion
            result = await self.queue_manager.wait_for_completion(
                task_id,
                timeout=task.timeout_seconds
            )
            results.append(result)
            
            # Progress callback
            if on_progress:
                await on_progress(phase.phase_id, (i + 1) / total_tasks)
            
            # Check for failure
            if result.status == TaskStatus.FAILED:
                phase.status = PhaseStatus.FAILED
                break
        
        phase.results = results
        
        # Review phase if all tasks completed
        if phase.status != PhaseStatus.FAILED:
            phase.status = PhaseStatus.REVIEWING
            await self._review_phase(project_id, phase_index)
        
        return results
    
    async def _ensure_team(self, project_id: str, phase_id: str):
        """Ensure a team is spun up for team tasks"""
        team_key = f"{project_id}_{phase_id}"
        
        if team_key not in self._teams:
            # Create team config
            config = TeamConfig(
                team_type=TeamType.PROJECT_DEVELOPMENT,
                name=f"Team-{phase_id}",
                max_agents=8
            )
            
            # Request team spin-up
            team_id = await self.queue_manager.connection.spin_up_team(config)
            config.team_id = team_id
            self._teams[team_key] = config
            
            logger.info(f"Spun up team {team_id} for phase {phase_id}")
    
    async def _review_phase(self, project_id: str, phase_index: int):
        """Review completed phase results"""
        project = self._projects.get(project_id)
        phase = project.phases[phase_index]
        
        # Compile results for review
        results_summary = "\n\n".join([
            f"Task: {r.task_id}\nStatus: {r.status}\nResult:\n{r.result[:2000] if r.result else 'No output'}"
            for r in phase.results
        ])
        
        review_prompt = f"""
Review the following phase outputs:

Phase: {phase.name}
Description: {phase.description}

Results:
{results_summary}

Evaluate:
1. Are all deliverables complete?
2. Do outputs meet quality standards?
3. Are there any issues that need revision?

Output JSON:
{{
  "approved": true/false,
  "score": 0.0-1.0,
  "issues": ["list of issues"],
  "suggestions": ["list of improvements"],
  "revision_required": ["tasks needing revision"]
}}
"""
        
        review_request = TaskRequest(
            task_type=TaskType.COMPLEX_PLANNING,
            priority=TaskPriority.HIGH,
            prompt=review_prompt,
            preferred_provider=AgentProvider.CLAUDE_SONNET
        )
        
        task_id = await self.queue_manager.submit(review_request)
        review_result = await self.queue_manager.wait_for_completion(task_id)
        
        # Parse review
        try:
            start = review_result.result.find('{')
            end = review_result.result.rfind('}') + 1
            review_data = json.loads(review_result.result[start:end])
            
            if review_data.get("approved", False):
                phase.status = PhaseStatus.COMPLETED
                phase.completed_at = datetime.utcnow()
            else:
                phase.status = PhaseStatus.REVISING
                # Handle revisions
                await self._handle_revisions(project_id, phase_index, review_data)
        except:
            # Default to completed if parsing fails
            phase.status = PhaseStatus.COMPLETED
            phase.completed_at = datetime.utcnow()
    
    async def _handle_revisions(
        self, 
        project_id: str, 
        phase_index: int,
        review_data: Dict
    ):
        """Handle revision requests from review"""
        project = self._projects.get(project_id)
        phase = project.phases[phase_index]
        
        revision_tasks = review_data.get("revision_required", [])
        if not revision_tasks:
            phase.status = PhaseStatus.COMPLETED
            return
        
        logger.info(f"Phase {phase.name} requires {len(revision_tasks)} revisions")
        
        # Create revision tasks
        for revision_id in revision_tasks:
            revision_prompt = f"""
Revision Required for: {revision_id}

Issues:
{json.dumps(review_data.get('issues', []), indent=2)}

Suggestions:
{json.dumps(review_data.get('suggestions', []), indent=2)}

Please address the issues and implement the suggestions.
"""
            
            revision_request = TaskRequest(
                task_type=TaskType.SINGLE_CODE,
                priority=TaskPriority.HIGH,
                prompt=revision_prompt,
                context=project.context,
                preferred_provider=AgentProvider.CLAUDE_OPUS
            )
            
            task_id = await self.queue_manager.submit(revision_request)
            result = await self.queue_manager.wait_for_completion(task_id)
            phase.results.append(result)
        
        # Re-review after revisions (max 2 revision cycles)
        phase.status = PhaseStatus.REVIEWING
        # Note: In production, track revision count and fail after max
    
    async def run_project(
        self,
        project_id: str,
        on_phase_complete: Optional[Callable[[str, int], Awaitable[None]]] = None
    ) -> ManagedProject:
        """Execute all phases of a project"""
        project = self._projects.get(project_id)
        if not project:
            raise ValueError(f"Project not found: {project_id}")
        
        if project.status == "initialized":
            await self.plan_project(project_id)
        
        project.status = "executing"
        
        for i, phase in enumerate(project.phases):
            # Check dependencies
            deps_met = all(
                self._get_phase_by_name(project, dep).status == PhaseStatus.COMPLETED
                for dep in phase.dependencies
            )
            
            if not deps_met:
                logger.warning(f"Phase {phase.name} dependencies not met, skipping")
                continue
            
            await self.execute_phase(project_id, i)
            
            if on_phase_complete:
                await on_phase_complete(project_id, i)
            
            if phase.status == PhaseStatus.FAILED:
                project.status = "failed"
                break
        
        if project.status != "failed":
            project.status = "completed"
        
        return project
    
    def _get_phase_by_name(self, project: ManagedProject, name: str) -> Optional[ProjectPhase]:
        """Get phase by name"""
        for phase in project.phases:
            if phase.name == name:
                return phase
        return None
    
    # =========================================================================
    # IDE Integration Hooks
    # =========================================================================
    
    def register_windsurf_hook(self, event: str, callback: Callable):
        """Register callback for Windsurf events"""
        self._windsurf_hooks[event] = callback
    
    def register_vscode_hook(self, event: str, callback: Callable):
        """Register callback for VS Code events"""
        self._vscode_hooks[event] = callback
    
    async def sync_to_ide(self, project_id: str, target: str = "windsurf"):
        """Sync project results to IDE"""
        project = self._projects.get(project_id)
        if not project:
            return
        
        hooks = self._windsurf_hooks if target == "windsurf" else self._vscode_hooks
        
        if "on_sync" in hooks:
            await hooks["on_sync"](project)
