# ctxforge

A highly extensible, configurable **context engine framework for LLM agents** — from single-agent chat loops to **multi-agent swarms** and **recursive self-improving (RSI) agents**.

ctxforge manages the full lifecycle of context *around* LLM calls — session management,
long-term memory, knowledge graphs, skills, evolving expertise, retrieval, compaction,
multi-agent coordination, and middleware — **without owning LLM inference**. It produces
a `Context` object and role-scoped tools you can plug into any LLM or agent framework
(OpenAI, Anthropic, MCP, LangChain, LangGraph, or a custom loop).

## Design principles

- **Inference-agnostic** — the engine never owns your agent loop; you inject an `ILLMProvider` where needed.
- **Protocol-based extensibility** — any duck-typed component can be plugged in via `protocols/`.
- **Configuration-driven** — everything is wired from a Pydantic `EngineConfig` (YAML/JSON/env).
- **Modular** — memory, graph, skills, expertise, retrieval, compaction, and middleware are independent subsystems.
- **Fail-closed agent security** — agent-callable tools enforce `AgentIdentity` permissions, reject cross-tenant `user_id` spoofing, and support optional `ApprovalStore` gating for high-impact mutations.

## Installation

```bash
pip install ctxforge
# with optional backends
pip install "ctxforge[openai,postgres,chromadb]"
# with LangChain tool export support
pip install "ctxforge[langchain]"
```

## Quick start

```python
import asyncio
from ctxforge.engine.factory import EngineFactory
from ctxforge.config.loader import load_config

async def main():
    config = load_config()  # defaults to mock providers + in-memory stores
    engine = await EngineFactory.create(config)

    # 1. Prepare context (before your LLM call)
    context = await engine.prepare_context(
        session_id="sess_123",
        user_id="user_456",
        user_input="What restaurants did I like?",
    )

    # 2. Send to any LLM
    messages = context.to_openai_messages()

    # 3. Record the turn (after the LLM response)
    await engine.record_turn(
        session_id="sess_123",
        user_id="user_456",
        user_input="What restaurants did I like?",
        assistant_response="You liked the Italian place downtown.",
    )

    await engine.close()

asyncio.run(main())
```

## Domain facades

Beyond `prepare_context()` and `record_turn()`, `CtxForge` exposes seven typed domain facades so orchestrators and autonomous agents can actively read, curate, delegate, and evolve context:

| Facade | Accessor | Capabilities |
|--------|----------|--------------|
| Memory | `engine.memory` | `search`, `search_unified`, `remember`, `update`, `supersede`, `forget`, `list_by_user`, `consolidate`, `get_preference_history`, `save_validated` |
| Sessions | `engine.sessions` | `get`, `list`, `update_state`, `compact`, `get_health`, `manage_context`, `query_timeline` |
| Knowledge Graph | `engine.graph` | `is_available`, `search_nodes`, `search_edges`, `search_episodes`, `get_neighborhood`, `build_context_section` |
| Skills | `engine.skills` | `list_available`, `match`, `load`, `register`, `propose_from_session`, `evaluate`, `execute`, `record_outcome`, `get_effectiveness`, `get_graduation_candidates`, `promote`, `retire_underperforming`, `get_dependencies`, `get_companions` |
| Expertise | `engine.expertise` | `create`, `load`, `add_item`, `retrieve`, `reflect_and_curate`, `snapshot`, `list_versions`, `diff`, `rollback` |
| Multi-Agent | `engine.agents` | `delegate_context`, `fork_session`, `merge_session`, `publish_to_blackboard`, `read_blackboard`, `delete_blackboard_entry` |
| Evolution (RSI) | `engine.evolution` | `begin_cycle`, `commit_cycle`, `rollback_cycle`, `get_cycle`, `list_cycles`, `run_sleep_cycle` |

### Multi-agent coordination (`engine.agents`)

```python
from ctxforge import DelegatedTask

# Fork a parent session into an isolated subagent session
# Default seed_mode="summary_and_recent" copies parent summary + trailing events
forked = await engine.agents.fork_session(
    parent_session_id="sess_parent",
    user_id="user_1",
    child_agent_id="worker-sql",
    keep_recent_events=4,
)

# Share intermediate artifacts on a team-isolated blackboard
await engine.agents.publish_to_blackboard(
    project_id="proj_billing",
    team_id="team_perf",
    key="index-plan",
    content="Add composite index on invoices(tenant_id, created_at)",
    agent_id="worker-sql",
)

# Prepare a focused, token-budgeted context package for a subagent
delegated_ctx = await engine.agents.delegate_context(
    user_id="user_1",
    parent_session_id="sess_parent",
    task=DelegatedTask(
        task_id="t-sql-1",
        description="Benchmark composite index",
        full_task_text="Run EXPLAIN ANALYZE on top 5 slow queries.",
    ),
    project_id="proj_billing",
    team_id="team_perf",
    include_blackboard=True,
    skill_names=["sql-tuning"],
)

# Merge child results back into the parent session ("summary", "events", or "observations")
await engine.agents.merge_session(
    child_session_id=forked.child_session_id,
    parent_session_id="sess_parent",
    user_id="user_1",
    strategy="summary",
)
```

### Recursive self-improvement (`engine.evolution`)

```python
from ctxforge.core.expertise import ExpertiseSection

# 1. Start a transactional evolution cycle (automatically snapshots baseline expertise)
cycle = await engine.evolution.begin_cycle(
    expertise_id="sql-playbook",
    agent_id="evolver-1",
    reason="Test query-rewriting heuristic",
    baseline_metrics={"pass_rate": 0.78},
)

# 2. Apply candidate mutations
await engine.expertise.add_item(
    expertise_id="sql-playbook",
    section=ExpertiseSection.HEURISTICS,
    content="Prefer keyset pagination over deep OFFSET scans",
)

# 3. Evaluate, then commit or roll back cleanly
if benchmark_pass_rate >= 0.78:
    result = await engine.evolution.commit_cycle(
        cycle_id=cycle.cycle_id,
        post_metrics={"pass_rate": benchmark_pass_rate},
    )
else:
    await engine.evolution.rollback_cycle(
        cycle_id=cycle.cycle_id,
        reason="Benchmark regression",
    )

# Offline maintenance: decay/prune memories, retire weak skills, promote proven skills
report = await engine.evolution.run_sleep_cycle(
    user_id="user_1",
    project_id="proj_billing",
    auto_retire_skills=True,
    auto_promote_skills=True,
)
```

## Agent identity, toolbox & MCP server

`AgentToolbox` exposes 29 built-in tools across five role presets (`READER`, `WORKER`, `ORCHESTRATOR`, `EVOLVER`, `FULL`) with fail-closed `AgentIdentity` permission checks, tenant-scoping enforcement (rejecting untrusted `user_id` arguments), and optional `ApprovalStore` gating.

```python
from ctxforge import AgentIdentity, AgentRole, MCPToolBridge, ToolPreset

identity = AgentIdentity(
    user_id="user_1",
    agent_id="orchestrator-1",
    role=AgentRole.ORCHESTRATOR,
    session_id="sess_123",
    project_id="proj_billing",
    team_id="team_perf",
)

# Export schemas for OpenAI, Anthropic, MCP, or raw JSON Schema
openai_tools = engine.toolbox.get_tools(
    preset=ToolPreset.ORCHESTRATOR,
    identity=identity,
    format="openai",  # "openai" | "anthropic" | "mcp" | "json_schema"
)

# Execute a model-issued tool call safely under trusted identity
result = await engine.toolbox.execute_tool(
    "ctx_search_memories",
    {"query": "pagination"},
    identity,
)

# Optional: derive a scoped child identity (inherits tenant scope & explicit denials)
worker_identity = identity.with_child_agent(
    agent_id="worker-1",
    role=AgentRole.WORKER,
)

# Optional: expose the same toolbox in-process or over MCP stdio
bridge = MCPToolBridge(engine.toolbox, identity, preset=ToolPreset.ORCHESTRATOR)
```

## CLI

```bash
ctxforge validate-config path/to/config.yaml
ctxforge list-components
ctxforge rebuild-indexes path/to/config.yaml --memory --memory-user-id u1

# Start a JSON-RPC 2.0 MCP server over stdio
ctxforge mcp-server \
  --user-id user_1 \
  --agent-id orchestrator-1 \
  --role orchestrator \
  --preset orchestrator \
  --project-id proj_billing \
  --config path/to/config.yaml
```

*(You can also invoke any subcommand via `python -m ctxforge ...`.)*

## Configuration

Configuration is a Pydantic model (`EngineConfig`) loaded from YAML, JSON, or env vars
(`CTXFORGE_*`). See `config/defaults.py` for all defaults and `config/base.py` for the schema.

```yaml
llm:
  provider: openai
  model: gpt-4o
storage:
  session:
    backend: redis
  memory:
    store_backend: postgres
    vector:
      backend: chromadb
      embedding:
        provider: openai
        model: text-embedding-3-small
```

## Key subsystems

| Subsystem | Location | Purpose |
|-----------|----------|---------|
| Engine | `engine/context_engine.py` | `prepare_context()` / `record_turn()` lifecycle + lazy facade accessors |
| Domain facades | `engine/facades/` | Typed agent APIs for memory, sessions, graph, skills, expertise, multi-agent, and RSI evolution |
| Agent identity | `core/agent_identity.py` | `AgentIdentity`, `AgentRole`, fine-grained `AgentPermission`, provenance |
| Toolbox & MCP | `tools/` | `AgentToolbox` (OpenAI/Anthropic/MCP/LangChain) and `MCPToolBridge` stdio server |
| Factory | `engine/factory.py` | Dependency-injection wiring from config |
| Registry | `engine/registry.py` | Pluggable component registry |
| Core models | `core/` | `Event`, `Session`, `MemoryItem`, `Expertise`, `Skill`, `Context` |
| Protocols | `protocols/` | Duck-typed contracts for extensibility |
| Memory | `core/memory.py`, `storage/`, `retrieval/` | Semantic/episodic/procedural memory + vector search + consolidation |
| Knowledge graph | `graph/` | Ontology-constrained extraction, Neo4j/in-memory stores |
| Skills | `core/skill.py`, `engine/services/skill_*` | Progressive-disclosure workflows, evaluation, sandboxed execution, graduation |
| Expertise | `expertise/` | ACE-style evolving playbooks with reflection, curation, snapshots, and rollback |
| Middleware | `middleware/` | PII redaction, approval gating, rate limiting, audit, skills, and more |

## Development

```bash
pip install -e ".[dev,all]"
pytest
ruff check .
mypy -p ctxforge
```

## License

Apache 2.0 — see [LICENSE](LICENSE).
