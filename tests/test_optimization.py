"""
Tests for Caching and Cost Optimization v0.2
=============================================
"""

import pytest
from datetime import datetime, timedelta

from shared.cache import (
    CacheEntry,
    CacheConfig,
    CacheStats,
    InMemoryCache,
    TieredCache,
    PromptCache,
)
from shared.cost_optimizer import (
    CostOptimizer,
    CostConfig,
    PromptCompressor,
    ModelRouter,
    TokenBudget,
    ModelPricing,
    TaskComplexity,
)
from shared.prompt_processor import (
    PromptProcessor,
    ProcessorConfig,
    PromptEnhancer,
    ContextPruner,
    QualityScorer,
    TemplateEngine,
    PromptQuality,
)


# =============================================================================
# CACHE TESTS
# =============================================================================

class TestCacheEntry:
    """Test CacheEntry model"""
    
    def test_create_entry(self):
        """Test creating a cache entry"""
        entry = CacheEntry(
            key="test-key",
            prompt_hash="abc123",
            prompt="Test prompt",
            response="Test response",
            provider="claude_sonnet_4.5",
            model="claude_sonnet_4.5",
            task_type="code",
        )
        assert entry.key == "test-key"
        assert entry.access_count == 0
    
    def test_entry_expiration(self):
        """Test entry expiration check"""
        entry = CacheEntry(
            key="test",
            prompt_hash="hash",
            prompt="prompt",
            response="response",
            provider="test",
            model="test",
            task_type="test",
            expires_at=datetime.utcnow() - timedelta(hours=1),
        )
        assert entry.is_expired() is True
    
    def test_entry_not_expired(self):
        """Test entry not expired"""
        entry = CacheEntry(
            key="test",
            prompt_hash="hash",
            prompt="prompt",
            response="response",
            provider="test",
            model="test",
            task_type="test",
            expires_at=datetime.utcnow() + timedelta(hours=1),
        )
        assert entry.is_expired() is False
    
    def test_touch_updates_access(self):
        """Test touch updates access count"""
        entry = CacheEntry(
            key="test",
            prompt_hash="hash",
            prompt="prompt",
            response="response",
            provider="test",
            model="test",
            task_type="test",
        )
        entry.touch()
        assert entry.access_count == 1


class TestInMemoryCache:
    """Test InMemoryCache"""
    
    @pytest.mark.asyncio
    async def test_set_and_get(self):
        """Test basic set and get"""
        cache = InMemoryCache(max_entries=100)
        
        entry = CacheEntry(
            key="test-key",
            prompt_hash="hash",
            prompt="Hello",
            response="World",
            provider="test",
            model="test",
            task_type="test",
        )
        
        await cache.set(entry)
        retrieved = await cache.get("test-key")
        
        assert retrieved is not None
        assert retrieved.response == "World"
    
    @pytest.mark.asyncio
    async def test_lru_eviction(self):
        """Test LRU eviction when at capacity"""
        cache = InMemoryCache(max_entries=2)
        
        for i in range(3):
            entry = CacheEntry(
                key=f"key-{i}",
                prompt_hash=f"hash-{i}",
                prompt=f"prompt-{i}",
                response=f"response-{i}",
                provider="test",
                model="test",
                task_type="test",
            )
            await cache.set(entry)
        
        # First entry should be evicted
        assert await cache.get("key-0") is None
        assert await cache.get("key-1") is not None
        assert await cache.get("key-2") is not None
    
    @pytest.mark.asyncio
    async def test_expired_entry_removed(self):
        """Test expired entries are removed on access"""
        cache = InMemoryCache()
        
        entry = CacheEntry(
            key="expired",
            prompt_hash="hash",
            prompt="prompt",
            response="response",
            provider="test",
            model="test",
            task_type="test",
            expires_at=datetime.utcnow() - timedelta(seconds=1),
        )
        
        await cache.set(entry)
        retrieved = await cache.get("expired")
        
        assert retrieved is None


class TestTieredCache:
    """Test TieredCache"""
    
    @pytest.mark.asyncio
    async def test_cache_hit_tracking(self):
        """Test cache statistics"""
        config = CacheConfig(
            persist_to_disk=False,
            semantic_enabled=False,
        )
        cache = TieredCache(config)
        
        # Miss
        result = await cache.get("test", "provider", "model")
        assert result is None
        assert cache.stats.misses == 1
        
        # Set and hit
        await cache.set(
            prompt="test",
            response="response",
            provider="provider",
            model="model",
            task_type="code",
        )
        
        result = await cache.get("test", "provider", "model")
        assert result is not None
        assert cache.stats.hits == 1


# =============================================================================
# COST OPTIMIZER TESTS
# =============================================================================

class TestModelPricing:
    """Test ModelPricing"""
    
    def test_get_cost_claude_opus(self):
        """Test cost calculation for Claude Opus"""
        cost = ModelPricing.get_cost(
            provider="claude_opus_4.5",
            input_tokens=1000,
            output_tokens=500,
        )
        # $15/1M input + $75/1M output
        expected = (1000 / 1_000_000) * 15 + (500 / 1_000_000) * 75
        assert abs(cost - expected) < 0.0001
    
    def test_get_cost_deepinfra(self):
        """Test cost calculation for DeepInfra"""
        cost = ModelPricing.get_cost(
            provider="deepinfra_qwen3",
            input_tokens=1000,
            output_tokens=1000,
        )
        # Much cheaper
        assert cost < 0.001
    
    def test_get_cheaper_alternative(self):
        """Test getting cheaper model"""
        alt = ModelPricing.get_cheaper_alternative("claude_opus_4.5")
        assert alt == "claude_sonnet_4.5"


class TestPromptCompressor:
    """Test PromptCompressor"""
    
    def test_basic_compression(self):
        """Test basic whitespace compression"""
        compressor = PromptCompressor()
        
        prompt = "Hello    world\n\n\n\nTest"
        result = compressor.compress(prompt)
        
        assert "whitespace_normalize" in result.techniques_applied
        assert result.compression_ratio <= 1.0
    
    def test_aggressive_compression(self):
        """Test aggressive compression with filler removal"""
        compressor = PromptCompressor(aggressive=True)
        
        prompt = "Please help me write a function. I was wondering if you could assist."
        result = compressor.compress(prompt)
        
        assert result.tokens_saved >= 0
    
    def test_code_preservation(self):
        """Test that code blocks are preserved"""
        compressor = PromptCompressor()
        
        prompt = "Fix this:\n```python\ndef hello():\n    print('world')\n```"
        result = compressor.compress(prompt)
        
        assert "```python" in result.compressed


class TestModelRouter:
    """Test ModelRouter"""
    
    def test_assess_simple_task(self):
        """Test simple task complexity assessment"""
        router = ModelRouter()
        
        complexity = router.assess_complexity(
            "summarize this text",
            task_type="summary",
        )
        
        assert complexity in [TaskComplexity.TRIVIAL, TaskComplexity.SIMPLE]
    
    def test_assess_complex_task(self):
        """Test complex task assessment"""
        router = ModelRouter()
        
        complexity = router.assess_complexity(
            "architect a distributed system with microservices",
            task_type="architecture",
        )
        
        assert complexity in [TaskComplexity.COMPLEX, TaskComplexity.EXPERT]
    
    def test_recommend_cheap_model(self):
        """Test cheap model recommendation"""
        router = ModelRouter(prefer_cheap=True)
        
        model, complexity, reason = router.recommend_model(
            "format this JSON",
            task_type="format",
        )
        
        # Should recommend cheap model for trivial task
        assert "deepinfra" in model or "haiku" in model


class TestTokenBudget:
    """Test TokenBudget"""
    
    def test_budget_check_allowed(self):
        """Test budget check when within limits"""
        budget = TokenBudget(hourly_limit=10.0)
        
        allowed, reason = budget.check_budget(0.01)
        
        assert allowed is True
        assert reason is None
    
    def test_budget_exhausted(self):
        """Test budget check when exhausted"""
        budget = TokenBudget(hourly_limit=0.01)
        
        # Record usage to exhaust
        budget.record_usage(0.02, 1000)
        
        allowed, reason = budget.check_budget(0.01)
        
        assert allowed is False
        assert "exhausted" in reason.lower()
    
    def test_usage_alerts(self):
        """Test alert generation at threshold"""
        budget = TokenBudget(
            hourly_limit=1.0,
            alert_threshold=0.5,
        )
        
        alerts = budget.record_usage(0.6, 1000)
        
        assert len(alerts) > 0


# =============================================================================
# PROMPT PROCESSOR TESTS
# =============================================================================

class TestQualityScorer:
    """Test QualityScorer"""
    
    def test_score_good_prompt(self):
        """Test scoring a well-formed prompt"""
        scorer = QualityScorer()
        
        prompt = """## Task
Write a Python function that sorts a list of integers.

## Requirements
- Use quicksort algorithm
- Handle empty lists
- Include type hints

## Expected Output
Complete function with docstring and tests.
"""
        score = scorer.score(prompt)
        
        assert score.level in [PromptQuality.GOOD, PromptQuality.EXCELLENT]
        assert score.structure > 0.5
    
    def test_score_poor_prompt(self):
        """Test scoring a poor prompt"""
        scorer = QualityScorer()
        
        prompt = "fix it"
        score = scorer.score(prompt)
        
        assert score.level in [PromptQuality.POOR, PromptQuality.FAIR]
        assert len(score.issues) > 0


class TestPromptEnhancer:
    """Test PromptEnhancer"""
    
    def test_add_structure(self):
        """Test adding structure to unstructured prompt"""
        enhancer = PromptEnhancer()
        
        prompt = "Write a function to calculate fibonacci numbers"
        enhanced, applied = enhancer.enhance(prompt, add_structure=True)
        
        assert "##" in enhanced or "Request" in enhanced
    
    def test_already_structured(self):
        """Test that structured prompts aren't over-modified"""
        enhancer = PromptEnhancer()
        
        prompt = "## Task\nWrite code\n\n## Requirements\n- Be fast"
        enhanced, applied = enhancer.enhance(prompt, add_structure=True)
        
        assert "added_structure" not in applied


class TestContextPruner:
    """Test ContextPruner"""
    
    def test_basic_pruning(self):
        """Test basic context pruning"""
        pruner = ContextPruner()
        
        context = """
        # Copyright 2024
        # Author: Test
        
        Some relevant content here.
        
        More relevant content.
        """
        
        pruned, changes = pruner.prune(context)
        
        assert "removed_boilerplate" in changes or len(pruned) <= len(context)
    
    def test_preserve_code_blocks(self):
        """Test that code blocks are preserved"""
        pruner = ContextPruner()
        
        context = """
        ```python
        def important():
            pass
        ```
        """
        
        pruned, _ = pruner.prune(context, preserve_code_blocks=True)
        
        assert "```python" in pruned


class TestTemplateEngine:
    """Test TemplateEngine"""
    
    def test_apply_template(self):
        """Test applying a template"""
        engine = TemplateEngine()
        
        rendered, missing = engine.apply(
            "code_generation",
            {
                "task_description": "Sort algorithm",
                "requirements": "- Fast\n- Stable",
                "context": "For integers",
                "language": "Python",
                "framework": "None",
                "style": "PEP8",
            },
        )
        
        assert "Sort algorithm" in rendered
        assert len(missing) == 0
    
    def test_auto_select_template(self):
        """Test auto-selecting template"""
        engine = TemplateEngine()
        
        template = engine.auto_select_template(
            "Please review this code for security issues"
        )
        
        assert template == "code_review"


class TestPromptProcessor:
    """Test PromptProcessor"""
    
    def test_full_processing(self):
        """Test full prompt processing pipeline"""
        config = ProcessorConfig(
            auto_enhance=True,
            score_prompts=True,
        )
        processor = PromptProcessor(config)
        
        result = processor.process(
            prompt="Write a sorting function",
            task_type="code",
        )
        
        assert result.quality_score is not None
        assert result.processed_tokens > 0
    
    def test_quick_check(self):
        """Test quick quality check"""
        processor = PromptProcessor()
        
        acceptable, issues = processor.quick_check("Write code to sort a list")
        
        assert isinstance(acceptable, bool)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
