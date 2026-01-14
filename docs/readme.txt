AI Offload Engine v0.2

Dynamic Offload Module + AI Multi-Agent Engine with caching, cost optimization, and prompt pre-processing.

Reduce host burden by offloading AI workloads to a remote engine that manages up to 2 teams x 12 agents from Claude, DeepInfra, and Perplexity.

===============================================================================

WHAT'S NEW IN V0.2

Prompt & Response Caching
- Tiered Cache: L1 (in-memory) → L2 (file) → L3 (semantic)
- Smart Eviction: LRU with configurable TTL
- Cost Tracking: Tokens saved, API calls avoided
- Cache Warming: Preload common prompts

API Cost Reduction
- Prompt Compression: Up to 30% token reduction
- Model Routing: Auto-select cheapest viable model
- Token Budgeting: Hourly/daily/monthly limits
- Pricing Database: Accurate cost calculation

Prompt Pre-submission
- Quality Scoring: Rate prompts before submission
- Auto-Enhancement: Add structure and constraints
- Context Pruning: Remove boilerplate, deduplicate
- Templates: Task-specific prompt templates

Quality Gates (from v0.2-rc1)
- Prompt injection detection
- Content safety validation
- Rate limiting per client
- Structured error handling

===============================================================================

ARCHITECTURE

Host Machine → Dynamic Offload Module → WebSocket (600Mb Link) → Remote Engine v0.2

Remote Engine Components:
- Cache (Tiered)
- Cost Optimizer
- Prompt Processor
- Quality Gate Validator
- Task Executor
- Team Orchestrator
- Agent Pool Manager (Claude, DeepInfra, Perplexity)

===============================================================================

QUICK START

Installation:
cd /Users/alex/Projects/ai-offload-engine
python -m venv venv
source venv/bin/activate
pip install -e .
cp .env.template .env
# Add your API keys

Start Remote Engine:
python -m remote_engine.src.engine_server

CLI Usage:
offload code "Create async Redis connection pool"
offload search "FastAPI production best practices"
offload review ./my_code.py --team-size 5

===============================================================================

CACHING SYSTEM

Tiered Cache Architecture:
Tier  Type              Speed    Persistence
L1    In-Memory (LRU)   <1ms     No
L2    File-based        ~5ms     Yes
L3    Semantic          ~50ms    Yes

Configuration example provided in Python code (see README.md for details)

Cache Statistics available at: http://localhost:8765/cache

===============================================================================

COST OPTIMIZATION

Prompt Compression reduces input tokens by:
- Normalizing whitespace
- Removing filler words
- Applying abbreviations
- Smart truncation preserving structure
- Deduplicating repeated content

Model Routing:
Complexity  Example Tasks          Recommended Model
TRIVIAL     format, convert        DeepInfra Llama
SIMPLE      summarize, explain     DeepInfra Qwen3
MODERATE    implement, debug       Claude Sonnet
COMPLEX     architect, optimize    Claude Sonnet
EXPERT      novel research         Claude Opus

Token Budgeting:
- Hourly limit: $10/hour
- Daily limit: $100/day
- Monthly limit: $1000/month
- Alert threshold: 80%

Pricing Database (per 1M tokens):
- claude_opus_4.5:    $15.00 input, $75.00 output
- claude_sonnet_4.5:  $3.00 input, $15.00 output
- deepinfra_qwen3:    $0.20 input, $0.60 output
- perplexity_sonar:   $1.00 input, $1.00 output

===============================================================================

PROMPT PRE-SUBMISSION

Quality Scoring: Rate prompts before submission to predict success

Prompt Enhancement: Automatically adds structure and constraints

Context Pruning: Removes boilerplate and extracts relevant content

Prompt Templates available for:
- code_generation
- code_review
- debugging
- research
- architecture
- documentation

Full Processing Pipeline available with configurable options

===============================================================================

MONITORING ENDPOINTS

GET  /health              Basic health check
GET  /stats               Full engine statistics
GET  /cache               Cache statistics
POST /cache/clear         Clear cache
GET  /costs               Cost optimization stats
GET  /budget              Budget status
GET  /gates               Quality gate chains
POST /api/v1/validate     Validate prompt

===============================================================================

CONFIGURATION

Environment Variables:
ENGINE_HOST=0.0.0.0
ENGINE_PORT=8765
NUM_WORKERS=3
ANTHROPIC_API_KEY=sk-ant-...
DEEPINFRA_API_KEY=...
PERPLEXITY_API_KEY=...
CACHE_ENABLED=true
CACHE_TTL_SECONDS=3600
CACHE_DIR=.cache/prompts
HOURLY_BUDGET=10.0
DAILY_BUDGET=100.0
MONTHLY_BUDGET=1000.0
DEFAULT_GATE_CHAIN=external_api_default

===============================================================================

PROJECT STRUCTURE

ai-offload-engine/
├── shared/
│   ├── models.py           # Pydantic models
│   ├── validators.py       # Quality gates
│   ├── cache.py            # Tiered caching
│   ├── cost_optimizer.py   # Cost reduction
│   └── prompt_processor.py # Pre-submission
├── host-module/
│   └── src/
│       └── offload_module.py
├── remote-engine/
│   └── src/
│       ├── engine_server.py
│       └── orchestration/
│           └── task_executor.py
├── tests/
│   ├── test_models.py
│   ├── test_validators.py
│   └── test_optimization.py
└── README.md

===============================================================================

TESTING

pytest tests/ -v
pytest tests/test_optimization.py -v
pytest tests/test_validators.py -v
pytest tests/ --cov=shared --cov-report=html

===============================================================================

LICENSE

MIT License - see LICENSE file for details

===============================================================================

Built for secure, cost-efficient, high-performance AI workload distribution.
