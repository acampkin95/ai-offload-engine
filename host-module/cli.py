#!/usr/bin/env python3
"""
AI Offload Engine - Command Line Interface
===========================================

Usage:
    offload code "Write a Python function to parse CSV files"
    offload search "latest Tailscale features 2025"
    offload research "Compare FastAPI vs Django for microservices"
    offload review path/to/code.py
    offload project "My App" "Build a REST API with auth"

Examples:
    # Coding with Opus 4.5
    offload code "Create async Redis connection pool" --priority high
    
    # Deep research
    offload research "WebSocket vs SSE comparison" --deep
    
    # Code review with 5-agent team
    offload review ./main.py --team-size 5
    
    # Full project offload
    offload project "API Gateway" "Build rate-limited API gateway" --language Python
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

# Ensure imports work
_project_root = Path(__file__).parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from dotenv import load_dotenv
load_dotenv()

from host_module.src.offload_module import DynamicOffloadModule, OffloadModuleConfig
from shared.models import TaskPriority


def print_header(title: str) -> None:
    """Print a formatted header."""
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def print_result(result: str, max_preview: int = 2000) -> None:
    """Print result with optional truncation."""
    if len(result) > max_preview:
        print(result[:max_preview])
        print(f"\n... [truncated, {len(result) - max_preview} more chars]")
    else:
        print(result)


async def cmd_code(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Execute coding task."""
    print_header("CODING TASK (Opus 4.5)")
    print(f"Prompt: {args.prompt[:100]}...")
    print(f"Priority: {args.priority}\n")
    
    result = await module.code(
        prompt=args.prompt,
        priority=TaskPriority[args.priority.upper()],
    )
    
    print_header("RESULT")
    print_result(result)


async def cmd_plan(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Execute planning task."""
    print_header("PLANNING TASK (Sonnet 4.5)")
    print(f"Prompt: {args.prompt[:100]}...\n")
    
    result = await module.plan(
        prompt=args.prompt,
        priority=TaskPriority[args.priority.upper()],
    )
    
    print_header("PLAN")
    print_result(result)


async def cmd_search(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Execute search task."""
    mode = "Deep Research" if args.deep else "Sonar"
    print_header(f"SEARCH ({mode})")
    print(f"Query: {args.query}\n")
    
    result = await module.search(
        query=args.query,
        deep=args.deep,
        priority=TaskPriority[args.priority.upper()],
    )
    
    print_header("RESULTS")
    print_result(result)


async def cmd_research(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Execute research task."""
    print_header("DEEP RESEARCH")
    print(f"Topic: {args.topic}")
    print(f"Plan first: {not args.no_plan}\n")
    
    result = await module.research(
        topic=args.topic,
        plan_first=not args.no_plan,
        priority=TaskPriority[args.priority.upper()],
    )
    
    print_header("RESEARCH")
    print_result(result)


async def cmd_review(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Execute code review task."""
    # Load code from file or use direct input
    code_input = args.code
    if os.path.exists(code_input):
        with open(code_input, "r") as f:
            code = f.read()
        source = f"File: {code_input}"
    else:
        code = code_input
        source = "Direct input"
    
    print_header(f"CODE REVIEW ({args.team_size}-Agent Team)")
    print(f"Source: {source}")
    print(f"Code length: {len(code)} chars\n")
    
    result = await module.code_review(
        code=code,
        team_size=args.team_size,
        priority=TaskPriority[args.priority.upper()],
    )
    
    print_header("REVIEW RESULTS")
    print(f"Status: {result.status}")
    print(f"Agents: {len(result.agents_used)}")
    
    if result.reviews:
        print("\nReviews:")
        for review in result.reviews:
            role = review.get("reviewer_role", "reviewer")
            score = review.get("score", 0)
            approved = "✓" if review.get("approved") else "✗"
            print(f"  [{role}] {approved} Score: {score:.2f}")
    
    if result.result:
        print("\nSynthesis:")
        print_result(result.result, max_preview=1500)


async def cmd_project(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Execute project offload task."""
    print_header("PROJECT OFFLOAD (12-Agent Team)")
    print(f"Name: {args.name}")
    print(f"Description: {args.description[:100]}...")
    print(f"Directory: {args.dir or os.getcwd()}")
    if args.language:
        print(f"Language: {args.language}")
    if args.framework:
        print(f"Framework: {args.framework}")
    print()
    
    project_id = await module.offload_project(
        name=args.name,
        description=args.description,
        working_directory=args.dir or os.getcwd(),
        language=args.language,
        framework=args.framework,
    )
    
    print_header("PROJECT STARTED")
    print(f"Project ID: {project_id}")
    print(f"\nTrack progress with:")
    print(f"  offload status {project_id}")


async def cmd_status(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Get task/project status."""
    print_header("STATUS")
    
    status = await module.get_project_status(args.id)
    
    if "error" in status:
        # Try as task ID
        task_status = await module.get_task_status(args.id)
        if task_status:
            print(f"Task: {args.id}")
            print(f"Status: {task_status}")
        else:
            print(f"Not found: {args.id}")
    else:
        print(f"Project: {status.get('name', args.id)}")
        print(f"Status: {status.get('status', 'unknown')}")
        print(f"Phase: {status.get('current_phase', 0) + 1}/{status.get('total_phases', '?')}")
        
        if status.get("phases"):
            print("\nPhases:")
            for i, phase in enumerate(status["phases"]):
                marker = "→" if i == status.get("current_phase") else " "
                print(f"  {marker} {i+1}. {phase['name']}: {phase['status']}")


async def cmd_stats(module: DynamicOffloadModule, args: argparse.Namespace) -> None:
    """Show module statistics."""
    print_header("MODULE STATISTICS")
    
    stats = module.stats
    print(f"Connected: {'✓' if stats['connected'] else '✗'}")
    print(f"Messages sent: {stats['messages_sent']}")
    print(f"Messages received: {stats['messages_received']}")
    print(f"\nQueue:")
    print(f"  Queued: {stats['queue']['queued']}")
    print(f"  Active: {stats['queue']['active']}")
    print(f"  Completed: {stats['queue']['completed']}")


def create_parser() -> argparse.ArgumentParser:
    """Create argument parser."""
    parser = argparse.ArgumentParser(
        prog="offload",
        description="AI Offload Engine CLI - Distribute AI tasks to remote engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    
    parser.add_argument(
        "--host",
        default=os.getenv("REMOTE_ENGINE_HOST", "100.64.0.1"),
        help="Remote engine host (default: $REMOTE_ENGINE_HOST or 100.64.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("REMOTE_ENGINE_PORT", "8765")),
        help="Remote engine port (default: $REMOTE_ENGINE_PORT or 8765)",
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Commands")
    
    # Code command
    p = subparsers.add_parser("code", help="Execute coding task (Opus 4.5)")
    p.add_argument("prompt", help="Coding task description")
    p.add_argument("--priority", default="normal", choices=["critical", "high", "normal", "low", "batch"])
    
    # Plan command
    p = subparsers.add_parser("plan", help="Execute planning task (Sonnet 4.5)")
    p.add_argument("prompt", help="Planning task description")
    p.add_argument("--priority", default="normal", choices=["critical", "high", "normal", "low", "batch"])
    
    # Search command
    p = subparsers.add_parser("search", help="Execute search (Perplexity)")
    p.add_argument("query", help="Search query")
    p.add_argument("--deep", action="store_true", help="Use deep research mode")
    p.add_argument("--priority", default="normal", choices=["critical", "high", "normal", "low", "batch"])
    
    # Research command
    p = subparsers.add_parser("research", help="Execute deep research")
    p.add_argument("topic", help="Research topic")
    p.add_argument("--no-plan", action="store_true", help="Skip planning phase")
    p.add_argument("--priority", default="normal", choices=["critical", "high", "normal", "low", "batch"])
    
    # Review command
    p = subparsers.add_parser("review", help="Execute code review (5-agent team)")
    p.add_argument("code", help="Code to review (file path or direct code)")
    p.add_argument("--team-size", type=int, default=5, help="Review team size (default: 5)")
    p.add_argument("--priority", default="normal", choices=["critical", "high", "normal", "low", "batch"])
    
    # Project command
    p = subparsers.add_parser("project", help="Offload entire project (12-agent team)")
    p.add_argument("name", help="Project name")
    p.add_argument("description", help="Project description")
    p.add_argument("--dir", help="Working directory (default: current)")
    p.add_argument("--language", help="Primary language (e.g., Python)")
    p.add_argument("--framework", help="Primary framework (e.g., FastAPI)")
    
    # Status command
    p = subparsers.add_parser("status", help="Check task/project status")
    p.add_argument("id", help="Task or project ID")
    
    # Stats command
    subparsers.add_parser("stats", help="Show module statistics")
    
    return parser


async def main() -> None:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Command handlers
    handlers = {
        "code": cmd_code,
        "plan": cmd_plan,
        "search": cmd_search,
        "research": cmd_research,
        "review": cmd_review,
        "project": cmd_project,
        "status": cmd_status,
        "stats": cmd_stats,
    }
    
    handler = handlers.get(args.command)
    if not handler:
        parser.print_help()
        return
    
    # Create module and run
    config = OffloadModuleConfig(
        engine_host=args.host,
        engine_port=args.port,
    )
    
    module = DynamicOffloadModule(config)
    
    try:
        async with module.session():
            await handler(module, args)
    except ConnectionRefusedError:
        print(f"\n❌ Cannot connect to engine at {args.host}:{args.port}")
        print("   Make sure the remote engine is running.")
    except KeyboardInterrupt:
        print("\n\nCancelled.")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
