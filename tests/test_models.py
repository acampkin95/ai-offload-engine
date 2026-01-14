"""
Tests for Shared Models
=======================
"""

import pytest
from datetime import datetime

from shared.models import (
    TaskType,
    TaskPriority,
    TaskStatus,
    AgentProvider,
    TeamType,
    TaskRequest,
    TaskResult,
    TaskContext,
    TeamConfig,
    ProtocolMessage,
    EngineCommand,
    EngineEvent,
)


class TestEnums:
    """Test enum definitions."""
    
    def test_task_types(self):
        assert TaskType.SINGLE_CODE.value == "single_code"
        assert TaskType.CODE_REVIEW.value == "code_review"
    
    def test_task_priorities(self):
        assert TaskPriority.CRITICAL.value == "critical"
        assert TaskPriority.BATCH.value == "batch"


class TestTaskRequest:
    """Test TaskRequest model."""
    
    def test_create_basic_request(self):
        request = TaskRequest(
            task_type=TaskType.SINGLE_CODE,
            prompt="Write a hello world function",
        )
        assert request.task_id is not None
        assert request.priority == TaskPriority.NORMAL
    
    def test_create_team_request(self):
        request = TaskRequest(
            task_type=TaskType.CODE_REVIEW,
            prompt="Review this code",
            require_team=True,
            team_type=TeamType.CODE_REVIEW_TEAM,
            team_size=5,
        )
        assert request.require_team is True
        assert request.team_size == 5


class TestTaskResult:
    """Test TaskResult model."""
    
    def test_completed_result(self):
        result = TaskResult(
            task_id="test-123",
            status=TaskStatus.COMPLETED,
            result="def hello(): return 'world'",
        )
        assert result.status == TaskStatus.COMPLETED
    
    def test_failed_result(self):
        result = TaskResult(
            task_id="test-456",
            status=TaskStatus.FAILED,
            error="Timeout",
        )
        assert result.error == "Timeout"


class TestProtocolMessage:
    """Test ProtocolMessage model."""
    
    def test_command_message(self):
        message = ProtocolMessage(command=EngineCommand.PING)
        assert message.command == EngineCommand.PING
        assert message.message_id is not None
    
    def test_serialization(self):
        message = ProtocolMessage(command=EngineCommand.PING)
        json_str = message.model_dump_json()
        restored = ProtocolMessage.model_validate_json(json_str)
        assert restored.command == EngineCommand.PING


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
