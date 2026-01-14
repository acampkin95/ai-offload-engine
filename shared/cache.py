"""
Prompt & Response Cache v0.2
============================
Multi-tier caching for API cost reduction.

Tiers:
1. Exact Match (hash-based) - O(1) lookup
2. Semantic Similarity (embedding-based) - Approximate matching
3. Persistent (file/Redis) - Cross-session caching

Features:
- TTL-based expiration
- LRU eviction
- Cost tracking
- Cache warming
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import pickle
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Generic

from pydantic import BaseModel, Field

__all__ = [
    "CacheEntry",
    "CacheConfig",
    "CacheStats",
    "PromptCache",
    "InMemoryCache",
    "FileCache",
    "SemanticCache",
    "TieredCache",
    "get_cache",
]

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class CacheEntry:
    """Cached prompt/response pair"""
    key: str
    prompt_hash: str
    prompt: str
    response: str
    
    # Metadata
    provider: str
    model: str
    task_type: str
    
    # Tokens & cost
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost: float = 0.0
    
    # Timing
    created_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: Optional[datetime] = None
    last_accessed: datetime = field(default_factory=datetime.utcnow)
    access_count: int = 0
    
    # Semantic
    embedding: Optional[List[float]] = None
    similarity_threshold: float = 0.95
    
    def is_expired(self) -> bool:
        """Check if entry has expired"""
        if self.expires_at is None:
            return False
        return datetime.utcnow() > self.expires_at
    
    def touch(self) -> None:
        """Update last accessed time"""
        self.last_accessed = datetime.utcnow()
        self.access_count += 1
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            "key": self.key,
            "prompt_hash": self.prompt_hash,
            "prompt": self.prompt,
            "response": self.response,
            "provider": self.provider,
            "model": self.model,
            "task_type": self.task_type,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost": self.estimated_cost,
            "created_at": self.created_at.isoformat(),
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "last_accessed": self.last_accessed.isoformat(),
            "access_count": self.access_count,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CacheEntry":
        """Create from dictionary"""
        return cls(
            key=data["key"],
            prompt_hash=data["prompt_hash"],
            prompt=data["prompt"],
            response=data["response"],
            provider=data["provider"],
            model=data["model"],
            task_type=data["task_type"],
            input_tokens=data.get("input_tokens", 0),
            output_tokens=data.get("output_tokens", 0),
            estimated_cost=data.get("estimated_cost", 0.0),
            created_at=datetime.fromisoformat(data["created_at"]),
            expires_at=datetime.fromisoformat(data["expires_at"]) if data.get("expires_at") else None,
            last_accessed=datetime.fromisoformat(data["last_accessed"]),
            access_count=data.get("access_count", 0),
        )


class CacheConfig(BaseModel):
    """Cache configuration"""
    # General
    enabled: bool = True
    default_ttl_seconds: int = 3600  # 1 hour
    max_entries: int = 10000
    
    # Exact match
    exact_match_enabled: bool = True
    
    # Semantic matching
    semantic_enabled: bool = False
    similarity_threshold: float = 0.92
    embedding_model: str = "text-embedding-3-small"
    
    # Persistence
    persist_to_disk: bool = True
    cache_dir: str = ".cache/prompts"
    
    # Cost tracking
    track_savings: bool = True
    
    # Eviction
    eviction_policy: str = "lru"  # lru, lfu, fifo
    eviction_batch_size: int = 100


class CacheStats(BaseModel):
    """Cache statistics"""
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    entries: int = 0
    
    # Cost savings
    tokens_saved: int = 0
    cost_saved: float = 0.0
    api_calls_saved: int = 0
    
    # Timing
    avg_lookup_ms: float = 0.0
    total_lookups: int = 0
    
    @property
    def hit_rate(self) -> float:
        """Calculate cache hit rate"""
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0
    
    def record_hit(self, entry: CacheEntry) -> None:
        """Record a cache hit"""
        self.hits += 1
        self.tokens_saved += entry.input_tokens + entry.output_tokens
        self.cost_saved += entry.estimated_cost
        self.api_calls_saved += 1
    
    def record_miss(self) -> None:
        """Record a cache miss"""
        self.misses += 1


class CacheBackend(ABC):
    """Abstract cache backend"""
    
    @abstractmethod
    async def get(self, key: str) -> Optional[CacheEntry]:
        """Get entry by key"""
        pass
    
    @abstractmethod
    async def set(self, entry: CacheEntry) -> None:
        """Store entry"""
        pass
    
    @abstractmethod
    async def delete(self, key: str) -> bool:
        """Delete entry"""
        pass
    
    @abstractmethod
    async def clear(self) -> int:
        """Clear all entries, return count"""
        pass
    
    @abstractmethod
    async def size(self) -> int:
        """Get number of entries"""
        pass


class InMemoryCache(CacheBackend):
    """
    In-memory LRU cache.
    
    Features:
    - O(1) lookup
    - LRU eviction
    - Thread-safe with asyncio lock
    """
    
    def __init__(self, max_entries: int = 10000):
        self.max_entries = max_entries
        self._cache: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = asyncio.Lock()
    
    async def get(self, key: str) -> Optional[CacheEntry]:
        async with self._lock:
            if key not in self._cache:
                return None
            
            entry = self._cache[key]
            
            # Check expiration
            if entry.is_expired():
                del self._cache[key]
                return None
            
            # Move to end (most recently used)
            self._cache.move_to_end(key)
            entry.touch()
            return entry
    
    async def set(self, entry: CacheEntry) -> None:
        async with self._lock:
            # Evict if at capacity
            while len(self._cache) >= self.max_entries:
                self._cache.popitem(last=False)
            
            self._cache[entry.key] = entry
            self._cache.move_to_end(entry.key)
    
    async def delete(self, key: str) -> bool:
        async with self._lock:
            if key in self._cache:
                del self._cache[key]
                return True
            return False
    
    async def clear(self) -> int:
        async with self._lock:
            count = len(self._cache)
            self._cache.clear()
            return count
    
    async def size(self) -> int:
        return len(self._cache)
    
    async def get_all_keys(self) -> List[str]:
        """Get all cache keys"""
        async with self._lock:
            return list(self._cache.keys())


class FileCache(CacheBackend):
    """
    File-based persistent cache.
    
    Features:
    - Survives restarts
    - JSON serialization
    - Automatic directory management
    """
    
    def __init__(self, cache_dir: str = ".cache/prompts"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._index_file = self.cache_dir / "index.json"
        self._index: Dict[str, str] = {}
        self._lock = asyncio.Lock()
        self._load_index()
    
    def _load_index(self) -> None:
        """Load cache index from disk"""
        if self._index_file.exists():
            try:
                with open(self._index_file, "r") as f:
                    self._index = json.load(f)
            except Exception as e:
                logger.warning(f"Failed to load cache index: {e}")
                self._index = {}
    
    def _save_index(self) -> None:
        """Save cache index to disk"""
        try:
            with open(self._index_file, "w") as f:
                json.dump(self._index, f)
        except Exception as e:
            logger.warning(f"Failed to save cache index: {e}")
    
    def _get_entry_path(self, key: str) -> Path:
        """Get file path for entry"""
        safe_key = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{safe_key}.json"
    
    async def get(self, key: str) -> Optional[CacheEntry]:
        async with self._lock:
            if key not in self._index:
                return None
            
            path = self._get_entry_path(key)
            if not path.exists():
                del self._index[key]
                self._save_index()
                return None
            
            try:
                with open(path, "r") as f:
                    data = json.load(f)
                entry = CacheEntry.from_dict(data)
                
                if entry.is_expired():
                    path.unlink(missing_ok=True)
                    del self._index[key]
                    self._save_index()
                    return None
                
                entry.touch()
                with open(path, "w") as f:
                    json.dump(entry.to_dict(), f)
                
                return entry
                
            except Exception as e:
                logger.warning(f"Failed to read cache entry: {e}")
                return None
    
    async def set(self, entry: CacheEntry) -> None:
        async with self._lock:
            path = self._get_entry_path(entry.key)
            try:
                with open(path, "w") as f:
                    json.dump(entry.to_dict(), f)
                self._index[entry.key] = str(path)
                self._save_index()
            except Exception as e:
                logger.warning(f"Failed to write cache entry: {e}")
    
    async def delete(self, key: str) -> bool:
        async with self._lock:
            if key not in self._index:
                return False
            
            path = self._get_entry_path(key)
            path.unlink(missing_ok=True)
            del self._index[key]
            self._save_index()
            return True
    
    async def clear(self) -> int:
        async with self._lock:
            count = 0
            for key in list(self._index.keys()):
                path = self._get_entry_path(key)
                path.unlink(missing_ok=True)
                count += 1
            self._index.clear()
            self._save_index()
            return count
    
    async def size(self) -> int:
        return len(self._index)


class SemanticCache:
    """
    Semantic similarity cache using embeddings.
    
    Features:
    - Finds similar prompts even if not exact match
    - Configurable similarity threshold
    - Embedding caching
    """
    
    def __init__(
        self,
        backend: CacheBackend,
        similarity_threshold: float = 0.92,
        embedding_func: Optional[Callable[[str], List[float]]] = None,
    ):
        self.backend = backend
        self.similarity_threshold = similarity_threshold
        self._embedding_func = embedding_func
        self._embeddings: Dict[str, List[float]] = {}
        self._lock = asyncio.Lock()
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Calculate cosine similarity between two vectors"""
        dot_product = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        
        if norm_a == 0 or norm_b == 0:
            return 0.0
        
        return dot_product / (norm_a * norm_b)
    
    async def _get_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding for text"""
        if self._embedding_func is None:
            return None
        
        try:
            return self._embedding_func(text)
        except Exception as e:
            logger.warning(f"Failed to get embedding: {e}")
            return None
    
    async def find_similar(
        self,
        prompt: str,
        threshold: Optional[float] = None,
    ) -> Optional[Tuple[CacheEntry, float]]:
        """
        Find semantically similar cached entry.
        
        Returns (entry, similarity_score) if found, None otherwise.
        """
        threshold = threshold or self.similarity_threshold
        
        query_embedding = await self._get_embedding(prompt)
        if query_embedding is None:
            return None
        
        best_match: Optional[CacheEntry] = None
        best_score = 0.0
        
        async with self._lock:
            for key, embedding in self._embeddings.items():
                score = self._cosine_similarity(query_embedding, embedding)
                
                if score > best_score and score >= threshold:
                    entry = await self.backend.get(key)
                    if entry is not None:
                        best_match = entry
                        best_score = score
        
        if best_match:
            return (best_match, best_score)
        return None
    
    async def store_with_embedding(
        self,
        entry: CacheEntry,
        embedding: Optional[List[float]] = None,
    ) -> None:
        """Store entry with its embedding"""
        if embedding is None:
            embedding = await self._get_embedding(entry.prompt)
        
        await self.backend.set(entry)
        
        if embedding:
            async with self._lock:
                self._embeddings[entry.key] = embedding
                entry.embedding = embedding


class TieredCache:
    """
    Multi-tier cache with exact match and semantic fallback.
    
    Lookup order:
    1. L1: In-memory exact match (fastest)
    2. L2: File-based exact match (persistent)
    3. L3: Semantic similarity (approximate)
    """
    
    def __init__(self, config: Optional[CacheConfig] = None):
        self.config = config or CacheConfig()
        
        # L1: In-memory
        self._l1 = InMemoryCache(max_entries=self.config.max_entries)
        
        # L2: File-based
        self._l2: Optional[FileCache] = None
        if self.config.persist_to_disk:
            self._l2 = FileCache(cache_dir=self.config.cache_dir)
        
        # L3: Semantic
        self._l3: Optional[SemanticCache] = None
        if self.config.semantic_enabled:
            self._l3 = SemanticCache(
                backend=self._l1,
                similarity_threshold=self.config.similarity_threshold,
            )
        
        # Stats
        self.stats = CacheStats()
    
    def _hash_prompt(self, prompt: str, provider: str, model: str) -> str:
        """Generate cache key from prompt and context"""
        content = f"{provider}:{model}:{prompt}"
        return hashlib.sha256(content.encode()).hexdigest()[:32]
    
    async def get(
        self,
        prompt: str,
        provider: str,
        model: str,
        allow_semantic: bool = True,
    ) -> Optional[CacheEntry]:
        """
        Get cached response for prompt.
        
        Checks tiers in order: L1 → L2 → L3 (semantic)
        """
        if not self.config.enabled:
            return None
        
        start_time = time.time()
        key = self._hash_prompt(prompt, provider, model)
        
        # L1: In-memory
        entry = await self._l1.get(key)
        if entry:
            self.stats.record_hit(entry)
            self._update_lookup_time(start_time)
            logger.debug(f"Cache L1 hit: {key[:8]}...")
            return entry
        
        # L2: File-based
        if self._l2:
            entry = await self._l2.get(key)
            if entry:
                # Promote to L1
                await self._l1.set(entry)
                self.stats.record_hit(entry)
                self._update_lookup_time(start_time)
                logger.debug(f"Cache L2 hit: {key[:8]}...")
                return entry
        
        # L3: Semantic
        if allow_semantic and self._l3 and self.config.semantic_enabled:
            result = await self._l3.find_similar(prompt)
            if result:
                entry, score = result
                self.stats.record_hit(entry)
                self._update_lookup_time(start_time)
                logger.debug(f"Cache L3 hit (semantic, {score:.2%}): {key[:8]}...")
                return entry
        
        self.stats.record_miss()
        self._update_lookup_time(start_time)
        return None
    
    async def set(
        self,
        prompt: str,
        response: str,
        provider: str,
        model: str,
        task_type: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated_cost: float = 0.0,
        ttl_seconds: Optional[int] = None,
    ) -> CacheEntry:
        """Store response in cache"""
        key = self._hash_prompt(prompt, provider, model)
        ttl = ttl_seconds or self.config.default_ttl_seconds
        
        entry = CacheEntry(
            key=key,
            prompt_hash=hashlib.md5(prompt.encode()).hexdigest(),
            prompt=prompt,
            response=response,
            provider=provider,
            model=model,
            task_type=task_type,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost=estimated_cost,
            expires_at=datetime.utcnow() + timedelta(seconds=ttl),
        )
        
        # Store in all tiers
        await self._l1.set(entry)
        
        if self._l2:
            await self._l2.set(entry)
        
        if self._l3:
            await self._l3.store_with_embedding(entry)
        
        self.stats.entries = await self._l1.size()
        logger.debug(f"Cached: {key[:8]}... (ttl={ttl}s)")
        
        return entry
    
    async def invalidate(
        self,
        prompt: str,
        provider: str,
        model: str,
    ) -> bool:
        """Invalidate cached entry"""
        key = self._hash_prompt(prompt, provider, model)
        
        deleted = await self._l1.delete(key)
        if self._l2:
            deleted = await self._l2.delete(key) or deleted
        
        return deleted
    
    async def clear(self) -> int:
        """Clear all cache entries"""
        count = await self._l1.clear()
        if self._l2:
            count += await self._l2.clear()
        
        self.stats = CacheStats()
        return count
    
    def _update_lookup_time(self, start_time: float) -> None:
        """Update average lookup time"""
        elapsed_ms = (time.time() - start_time) * 1000
        total = self.stats.total_lookups
        
        self.stats.avg_lookup_ms = (
            (self.stats.avg_lookup_ms * total + elapsed_ms) / (total + 1)
        )
        self.stats.total_lookups = total + 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get cache statistics"""
        return {
            "enabled": self.config.enabled,
            "hit_rate": f"{self.stats.hit_rate:.1%}",
            "hits": self.stats.hits,
            "misses": self.stats.misses,
            "entries": self.stats.entries,
            "tokens_saved": self.stats.tokens_saved,
            "cost_saved": f"${self.stats.cost_saved:.4f}",
            "api_calls_saved": self.stats.api_calls_saved,
            "avg_lookup_ms": f"{self.stats.avg_lookup_ms:.2f}ms",
        }


class PromptCache(TieredCache):
    """
    Main cache interface for prompt/response caching.
    
    Extends TieredCache with convenience methods for common operations.
    """
    
    async def get_or_execute(
        self,
        prompt: str,
        provider: str,
        model: str,
        task_type: str,
        executor: Callable[[], Any],
        ttl_seconds: Optional[int] = None,
    ) -> Tuple[Any, bool]:
        """
        Get cached response or execute and cache.
        
        Returns (response, was_cached).
        """
        # Check cache
        entry = await self.get(prompt, provider, model)
        if entry:
            return entry.response, True
        
        # Execute
        result = await executor() if asyncio.iscoroutinefunction(executor) else executor()
        
        # Extract response and tokens
        if isinstance(result, dict):
            response = result.get("content", str(result))
            input_tokens = result.get("input_tokens", 0)
            output_tokens = result.get("output_tokens", 0)
            cost = result.get("cost", 0.0)
        else:
            response = str(result)
            input_tokens = len(prompt) // 4
            output_tokens = len(response) // 4
            cost = 0.0
        
        # Cache
        await self.set(
            prompt=prompt,
            response=response,
            provider=provider,
            model=model,
            task_type=task_type,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost=cost,
            ttl_seconds=ttl_seconds,
        )
        
        return response, False
    
    async def warm(
        self,
        entries: List[Dict[str, Any]],
    ) -> int:
        """
        Warm cache with pre-computed entries.
        
        Useful for loading common prompts at startup.
        """
        count = 0
        for entry_data in entries:
            try:
                await self.set(**entry_data)
                count += 1
            except Exception as e:
                logger.warning(f"Failed to warm cache entry: {e}")
        
        logger.info(f"Cache warmed with {count} entries")
        return count


# Global cache instance
_cache: Optional[PromptCache] = None


def get_cache(config: Optional[CacheConfig] = None) -> PromptCache:
    """Get global cache instance"""
    global _cache
    if _cache is None:
        _cache = PromptCache(config)
    return _cache
