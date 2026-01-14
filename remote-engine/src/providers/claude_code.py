"""
Claude Code OAuth Integration
=============================
Integrates Claude Code via OAuth token for maximum agentic coding capabilities.
"""

import asyncio
import logging
import os
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
from datetime import datetime
import httpx
import json

logger = logging.getLogger(__name__)


@dataclass
class ClaudeCodeSession:
    """Active Claude Code session"""
    session_id: str
    workspace_path: str
    created_at: datetime
    last_activity: datetime
    active_tools: List[str]


class ClaudeCodeClient:
    """
    Client for Claude Code agentic coding.
    Uses OAuth token for authentication.
    """
    
    BASE_URL = "https://api.anthropic.com"
    CLAUDE_CODE_ENDPOINT = "/v1/claude-code"
    
    # Tools available in Claude Code
    AVAILABLE_TOOLS = [
        "bash",
        "read_file", 
        "write_file",
        "edit_file",
        "search_files",
        "list_directory",
        "web_search",
        "create_task"
    ]
    
    def __init__(
        self,
        oauth_token: Optional[str] = None,
        workspace_path: Optional[str] = None,
        timeout: float = 300.0
    ):
        self.oauth_token = oauth_token or os.getenv("CLAUDE_CODE_OAUTH_TOKEN")
        self.workspace_path = workspace_path or os.getcwd()
        self.timeout = timeout
        
        if not self.oauth_token:
            logger.warning("No Claude Code OAuth token provided")
        
        self.client = httpx.AsyncClient(
            base_url=self.BASE_URL,
            timeout=timeout,
            headers=self._get_headers()
        )
        
        self.active_session: Optional[ClaudeCodeSession] = None
    
    def _get_headers(self) -> Dict[str, str]:
        """Get auth headers"""
        return {
            "Authorization": f"Bearer {self.oauth_token}",
            "Content-Type": "application/json",
            "anthropic-version": "2024-01-01",
            "anthropic-beta": "claude-code-2025-01-01"
        }
    
    async def start_session(
        self,
        workspace_path: Optional[str] = None,
        tools: Optional[List[str]] = None
    ) -> ClaudeCodeSession:
        """Start a new Claude Code session"""
        workspace = workspace_path or self.workspace_path
        active_tools = tools or self.AVAILABLE_TOOLS
        
        payload = {
            "workspace": {
                "path": workspace,
                "tools": active_tools
            },
            "model": "claude-opus-4-20250514",
            "session_config": {
                "max_turns": 50,
                "auto_continue": True,
                "allow_file_modifications": True
            }
        }
        
        try:
            response = await self.client.post(
                f"{self.CLAUDE_CODE_ENDPOINT}/sessions",
                json=payload
            )
            response.raise_for_status()
            data = response.json()
            
            self.active_session = ClaudeCodeSession(
                session_id=data["session_id"],
                workspace_path=workspace,
                created_at=datetime.utcnow(),
                last_activity=datetime.utcnow(),
                active_tools=active_tools
            )
            
            logger.info(f"Started Claude Code session: {self.active_session.session_id}")
            return self.active_session
            
        except httpx.HTTPError as e:
            logger.error(f"Failed to start Claude Code session: {e}")
            raise
    
    async def execute_task(
        self,
        task: str,
        context: Optional[str] = None,
        session_id: Optional[str] = None,
        stream: bool = False
    ) -> Dict[str, Any]:
        """Execute a coding task in Claude Code"""
        sid = session_id or (self.active_session.session_id if self.active_session else None)
        
        if not sid:
            session = await self.start_session()
            sid = session.session_id
        
        payload = {
            "session_id": sid,
            "message": {
                "role": "user",
                "content": task
            }
        }
        
        if context:
            payload["context"] = context
        
        try:
            if stream:
                return await self._execute_streaming(payload)
            else:
                response = await self.client.post(
                    f"{self.CLAUDE_CODE_ENDPOINT}/messages",
                    json=payload
                )
                response.raise_for_status()
                return response.json()
                
        except httpx.HTTPError as e:
            logger.error(f"Claude Code task failed: {e}")
            raise
    
    async def _execute_streaming(self, payload: Dict) -> Dict[str, Any]:
        """Execute with streaming response"""
        payload["stream"] = True
        
        async with self.client.stream(
            "POST",
            f"{self.CLAUDE_CODE_ENDPOINT}/messages",
            json=payload
        ) as response:
            full_response = {"content": [], "tool_calls": []}
            
            async for line in response.aiter_lines():
                if line.startswith("data: "):
                    data = json.loads(line[6:])
                    
                    if data.get("type") == "content_block_delta":
                        delta = data.get("delta", {})
                        if delta.get("type") == "text_delta":
                            full_response["content"].append(delta.get("text", ""))
                    
                    elif data.get("type") == "tool_use":
                        full_response["tool_calls"].append(data)
            
            full_response["content"] = "".join(full_response["content"])
            return full_response
    
    async def get_file_content(
        self,
        file_path: str,
        session_id: Optional[str] = None
    ) -> str:
        """Get file content from Claude Code workspace"""
        result = await self.execute_task(
            f"Read the contents of {file_path}",
            session_id=session_id
        )
        return result.get("content", "")
    
    async def write_file(
        self,
        file_path: str,
        content: str,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Write file via Claude Code"""
        return await self.execute_task(
            f"Write the following content to {file_path}:\n\n{content}",
            session_id=session_id
        )
    
    async def run_command(
        self,
        command: str,
        session_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Run shell command via Claude Code"""
        return await self.execute_task(
            f"Run this command and show the output: {command}",
            session_id=session_id
        )
    
    async def end_session(self, session_id: Optional[str] = None):
        """End a Claude Code session"""
        sid = session_id or (self.active_session.session_id if self.active_session else None)
        
        if not sid:
            return
        
        try:
            await self.client.delete(f"{self.CLAUDE_CODE_ENDPOINT}/sessions/{sid}")
            logger.info(f"Ended Claude Code session: {sid}")
            
            if self.active_session and self.active_session.session_id == sid:
                self.active_session = None
                
        except httpx.HTTPError as e:
            logger.warning(f"Failed to end session cleanly: {e}")
    
    async def close(self):
        """Close client and any active sessions"""
        if self.active_session:
            await self.end_session()
        await self.client.aclose()


class ClaudeCodeProvider:
    """
    Provider wrapper for Claude Code integration with the offload engine.
    Enables max agentic coding capabilities through Claude Code.
    """
    
    def __init__(self, oauth_token: Optional[str] = None):
        self.client = ClaudeCodeClient(oauth_token=oauth_token)
        self._sessions: Dict[str, ClaudeCodeSession] = {}
    
    async def create_coding_session(
        self,
        workspace_path: str,
        task_id: str
    ) -> str:
        """Create a new coding session for a task"""
        session = await self.client.start_session(workspace_path=workspace_path)
        self._sessions[task_id] = session
        return session.session_id
    
    async def execute_coding_task(
        self,
        task_id: str,
        prompt: str,
        context: Optional[str] = None
    ) -> Dict[str, Any]:
        """Execute coding task in session"""
        session = self._sessions.get(task_id)
        session_id = session.session_id if session else None
        
        return await self.client.execute_task(
            task=prompt,
            context=context,
            session_id=session_id
        )
    
    async def cleanup_session(self, task_id: str):
        """Cleanup session after task"""
        session = self._sessions.pop(task_id, None)
        if session:
            await self.client.end_session(session.session_id)
    
    async def shutdown(self):
        """Shutdown provider"""
        for task_id in list(self._sessions.keys()):
            await self.cleanup_session(task_id)
        await self.client.close()
