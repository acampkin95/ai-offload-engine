#!/usr/bin/env python3
"""
AI Offload Engine - Usage Examples
===================================
Demonstrates all capabilities of the offload module and remote engine.

Run with: python examples/usage_demo.py
"""

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from host_module.src.offload_module import DynamicOffloadModule, OffloadModuleConfig
from shared.models import TaskPriority, TaskContext


async def example_singular_tasks():
    """Examples of singular agent tasks"""
    print("\n" + "="*60)
    print("SINGULAR TASK EXAMPLES")
    print("="*60)
    
    config = OffloadModuleConfig.from_env()
    module = DynamicOffloadModule(config)
    
    async with module.session():
        # 1. Coding Task
        print("\n[1] Coding - Opus 4.5")
        result = await module.code("Create a Python async connection pool class")
        print(f"Preview: {result[:300]}...")
        
        # 2. Planning Task
        print("\n[2] Planning - Sonnet 4.5")
        result = await module.plan("Design architecture for real-time chat system")
        print(f"Preview: {result[:300]}...")
        
        # 3. Search Task
        print("\n[3] Search - Perplexity Sonar")
        result = await module.search("FastAPI production best practices 2025")
        print(f"Preview: {result[:300]}...")


async def example_team_tasks():
    """Multi-agent team examples"""
    print("\n" + "="*60)
    print("TEAM TASK EXAMPLES")
    print("="*60)
    
    config = OffloadModuleConfig.from_env()
    module = DynamicOffloadModule(config)
    
    async with module.session():
        # Code Review with 5 specialists
        print("\n[1] Code Review - 5 Agent Team")
        code = 'async def get_user(id): return await db.find(id)'
        result = await module.code_review(code=code, team_size=5)
        print(f"Status: {result.status}, Agents: {len(result.agents_used)}")
        
        # Parallel Research
        print("\n[2] Parallel Research - 6 Agent Team")
        result = await module.parallel_research("AI coding assistants comparison", team_size=6)
        print(f"Status: {result.status}")


async def main():
    print("AI OFFLOAD ENGINE - EXAMPLES")
    print("1. Singular Tasks\n2. Team Tasks")
    choice = input("Choice [1/2]: ").strip()
    
    if choice == "1":
        await example_singular_tasks()
    elif choice == "2":
        await example_team_tasks()

if __name__ == "__main__":
    asyncio.run(main())
