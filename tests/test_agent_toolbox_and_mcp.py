"""Tests for AgentToolbox, security/approval gating, MCPToolBridge, and CLI mcp-server."""

from __future__ import annotations

import io
import json

from ctxforge import (
    AgentIdentity,
    AgentRole,
    AgentToolbox,
    CtxForge,
    MCPToolBridge,
    ToolPreset,
)
from ctxforge.cli import build_parser
from ctxforge.config import EngineConfig
from ctxforge.core.expertise import ExpertiseSection
from ctxforge.engine.services.expertise_snapshot_service import (
    ExpertiseSnapshotService,
    InMemorySnapshotStore,
)
from ctxforge.engine.services.scoped_memory_service import ScopedMemoryService
from ctxforge.engine.services.skill_service import SkillService
from ctxforge.middleware.approval import InMemoryApprovalStore
from ctxforge.storage.memory.expertise import InMemoryExpertiseStore
from ctxforge.storage.memory.memory import InMemoryMemoryStore
from ctxforge.storage.memory.scoped_memory import InMemoryScopedMemoryStore
from ctxforge.storage.memory.session import InMemorySessionStore
from ctxforge.storage.memory.skill import InMemorySkillStore


def _make_engine() -> CtxForge:
    return CtxForge(
        config=EngineConfig(),
        session_store=InMemorySessionStore(),
        memory_store=InMemoryMemoryStore(),
        expertise_store=InMemoryExpertiseStore(),
        skill_service=SkillService(store=InMemorySkillStore()),
        scoped_memory_service=ScopedMemoryService(store=InMemoryScopedMemoryStore()),
        snapshot_service=ExpertiseSnapshotService(store=InMemorySnapshotStore()),
    )


# =============================================================================
# 1. Schema Export & Presets
# =============================================================================


class TestToolSchemasAndPresets:
    def test_schema_formats_openai_anthropic_mcp_json(self):
        engine = _make_engine()
        tb = engine.toolbox

        openai_tools = tb.get_tools(preset=ToolPreset.READER, format="openai")
        anthropic_tools = tb.get_tools(preset=ToolPreset.READER, format="anthropic")
        mcp_tools = tb.get_tools(preset=ToolPreset.READER, format="mcp")
        raw_tools = tb.get_tools(preset=ToolPreset.READER, format="json_schema")

        assert len(openai_tools) == len(anthropic_tools) == len(mcp_tools) == len(raw_tools)
        assert len(openai_tools) >= 8

        assert openai_tools[0]["type"] == "function"
        assert "parameters" in openai_tools[0]["function"]
        assert "input_schema" in anthropic_tools[0]
        assert "inputSchema" in mcp_tools[0]
        assert "parameters" in raw_tools[0]

    def test_preset_and_identity_filtering(self):
        engine = _make_engine()
        tb = engine.toolbox

        reader = AgentIdentity(user_id="u1", agent_id="r1", role=AgentRole.READER)
        orch = AgentIdentity(user_id="u1", agent_id="o1", role=AgentRole.ORCHESTRATOR)
        evolver = AgentIdentity(user_id="u1", agent_id="e1", role=AgentRole.EVOLVER)

        reader_names = {
            t["name"] for t in tb.get_tools(preset=ToolPreset.FULL, identity=reader, format="mcp")
        }
        assert "ctx_search_memories" in reader_names
        assert "ctx_remember" not in reader_names
        assert "ctx_fork_session" not in reader_names
        assert "ctx_begin_evolution_cycle" not in reader_names

        orch_names = {
            t["name"] for t in tb.get_tools(preset=ToolPreset.ORCHESTRATOR, identity=orch, format="mcp")
        }
        assert "ctx_fork_session" in orch_names
        assert "ctx_merge_session" in orch_names
        assert "ctx_delegate_context" in orch_names
        assert "ctx_publish_blackboard" in orch_names

        evo_names = {
            t["name"] for t in tb.get_tools(preset=ToolPreset.EVOLVER, identity=evolver, format="mcp")
        }
        assert "ctx_begin_evolution_cycle" in evo_names
        assert "ctx_commit_evolution_cycle" in evo_names
        assert "ctx_rollback_evolution_cycle" in evo_names
        assert "ctx_rollback_expertise" in evo_names
        assert "ctx_run_sleep_cycle" in evo_names


# =============================================================================
# 2. Fail-Closed Security, Prompt-Injection Isolation, & Approval Gating
# =============================================================================


class TestToolboxSecurityAndApproval:
    async def test_permission_denied_fail_closed(self):
        engine = _make_engine()
        reader = AgentIdentity(user_id="u1", agent_id="r1", role=AgentRole.READER)
        worker = AgentIdentity(user_id="u1", agent_id="w1", role=AgentRole.WORKER)

        res1 = await engine.toolbox.execute_tool(
            "ctx_remember", {"content": "Should fail"}, reader
        )
        assert not res1.ok
        assert res1.status == "permission_denied"

        res2 = await engine.toolbox.execute_tool(
            "ctx_rollback_expertise",
            {"expertise_id": "exp-1", "version": "v1"},
            worker,
        )
        assert not res2.ok
        assert res2.status == "permission_denied"

    async def test_prompt_injection_user_id_spoofing_rejected(self):
        engine = _make_engine()
        worker_u1 = AgentIdentity(user_id="u1", agent_id="w1", role=AgentRole.WORKER)
        worker_u2 = AgentIdentity(user_id="u2", agent_id="w2", role=AgentRole.WORKER)

        # Store a private memory for u2
        secret = await engine.memory.remember(user_id="u2", content="u2 private salary info")

        # Prompt-injected tool call trying to pass user_id="u2" as u1
        spoofed = await engine.toolbox.execute_tool(
            "ctx_search_memories",
            {"query": "salary", "user_id": "u2"},
            worker_u1,
        )
        assert not spoofed.ok
        assert spoofed.status == "validation_error"
        assert "agentidentity" in (spoofed.error or "").lower()

        # Trying to mutate or delete u2's memory_id directly as u1 must fail closed
        del_attempt = await engine.toolbox.execute_tool(
            "ctx_forget_memory",
            {"memory_id": secret.memory_id},
            worker_u1,
        )
        assert not del_attempt.ok
        assert del_attempt.status == "permission_denied"

        # u2 can still read their own memory
        own = await engine.toolbox.execute_tool(
            "ctx_search_memories",
            {"query": "salary"},
            worker_u2,
        )
        assert own.ok and len(own.data) == 1

    async def test_approval_store_gates_high_risk_mutations(self):
        engine = _make_engine()
        approval_store = InMemoryApprovalStore()
        tb = AgentToolbox(
            engine,
            approval_store=approval_store,
            require_approval_for_mutating=True,
        )
        evolver = AgentIdentity(
            user_id="u1", agent_id="evo-1", role=AgentRole.EVOLVER, session_id="s1"
        )

        # Read tool executes immediately without approval
        read_res = await tb.execute_tool("ctx_search_memories", {"query": "hello"}, evolver)
        assert read_res.ok and read_res.status == "ok"

        # High-risk mutating tool returns pending_approval and persists ApprovalRequest
        gate_res = await tb.execute_tool(
            "ctx_rollback_expertise",
            {"expertise_id": "sql", "version": "v1"},
            evolver,
        )
        assert not gate_res.ok
        assert gate_res.status == "pending_approval"
        req_id = gate_res.data["request_id"]
        assert req_id

        stored_req = await approval_store.get_request(req_id)
        assert stored_req is not None
        assert stored_req.proposed_metadata["tool_name"] == "ctx_rollback_expertise"
        assert stored_req.user_id == "u1"


# =============================================================================
# 3. End-to-End Multi-Agent & RSI Workflows Through AgentToolbox
# =============================================================================


class TestToolboxEndToEndWorkflows:
    async def test_multi_agent_fork_blackboard_merge_via_toolbox(self):
        engine = _make_engine()
        await engine.record_turn(
            session_id="parent-tb",
            user_id="u1",
            user_input="Plan release v2.0",
            assistant_response="Assigning checklist to worker",
        )

        orch = AgentIdentity(
            user_id="u1",
            agent_id="orch-main",
            role=AgentRole.ORCHESTRATOR,
            session_id="parent-tb",
            project_id="proj-rel",
            team_id="release",
        )

        fork_res = await engine.toolbox.execute_tool(
            "ctx_fork_session",
            {
                "parent_session_id": "parent-tb",
                "child_agent_id": "worker-qa",
                "task_description": "Verify changelog and migrations",
            },
            orch,
        )
        assert fork_res.ok
        child_session_id = fork_res.data["child_session_id"]
        assert fork_res.data["seed_mode"] == "summary_and_recent"

        worker = orch.with_child_agent(
            agent_id="worker-qa", role=AgentRole.WORKER, session_id=child_session_id
        )

        pub = await engine.toolbox.execute_tool(
            "ctx_publish_blackboard",
            {"key": "qa-status", "content": "All 12 migration scripts verified"},
            worker,
        )
        assert pub.ok

        await engine.record_turn(
            session_id=child_session_id,
            user_id="u1",
            user_input="Run QA suite",
            assistant_response="QA passed with zero regressions",
        )

        merge_res = await engine.toolbox.execute_tool(
            "ctx_merge_session",
            {
                "child_session_id": child_session_id,
                "parent_session_id": "parent-tb",
                "strategy": "summary",
            },
            orch,
        )
        assert merge_res.ok
        assert merge_res.data["events_merged"] == 1

        bb_read = await engine.toolbox.execute_tool("ctx_read_blackboard", {}, orch)
        assert bb_read.ok
        assert any(e["key"] == "qa-status" for e in bb_read.data)

    async def test_rsi_evolution_cycle_via_toolbox(self):
        engine = _make_engine()
        await engine.expertise.create(expertise_id="ops", name="Ops Playbook")
        await engine.expertise.add_item(
            expertise_id="ops",
            section=ExpertiseSection.STRATEGIES,
            content="Check error budgets before rollouts",
        )

        evolver = AgentIdentity(
            user_id="u1", agent_id="evo-bot", role=AgentRole.EVOLVER, project_id="proj-ops"
        )

        beg = await engine.toolbox.execute_tool(
            "ctx_begin_evolution_cycle",
            {
                "expertise_id": "ops",
                "reason": "Test canary heuristic",
                "baseline_metrics": {"mttr_score": 0.7},
            },
            evolver,
        )
        assert beg.ok
        cycle_id = beg.data["cycle_id"]

        await engine.expertise.add_item(
            expertise_id="ops",
            section=ExpertiseSection.STRATEGIES,
            content="Bad untested heuristic",
        )

        rb = await engine.toolbox.execute_tool(
            "ctx_rollback_evolution_cycle",
            {"cycle_id": cycle_id, "reason": "Regression detected"},
            evolver,
        )
        assert rb.ok
        assert rb.data["item_count"] == 1


# =============================================================================
# 4. MCPToolBridge & CLI mcp-server
# =============================================================================


class TestMCPBridgeAndCLI:
    async def test_mcp_jsonrpc_protocol_and_stdio_roundtrip(self):
        engine = _make_engine()
        ident = AgentIdentity(
            user_id="u1", agent_id="mcp-worker", role=AgentRole.WORKER, project_id="p1"
        )
        bridge = MCPToolBridge(engine.toolbox, ident, preset=ToolPreset.WORKER)

        requests = [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "ctx_remember",
                    "arguments": {"content": "MCP stored memory", "importance": 0.9},
                },
            },
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "ctx_search_memories",
                    "arguments": {"query": "MCP stored"},
                },
            },
            {"jsonrpc": "2.0", "id": 6, "method": "unknown/method"},
        ]

        stdin_lines = "\n".join(json.dumps(r) for r in requests) + "\n{bad json\n"
        stdin = io.StringIO(stdin_lines)
        stdout = io.StringIO()

        await bridge.run_stdio_server(stdin=stdin, stdout=stdout)

        responses = [json.loads(line) for line in stdout.getvalue().strip().splitlines()]
        # 6 requests with id + 1 parse error = 7 responses (notification yields no response)
        assert len(responses) == 7

        # 1. initialize
        assert responses[0]["id"] == 1
        assert responses[0]["result"]["serverInfo"]["name"] == "ctxforge"

        # 2. ping
        assert responses[1]["id"] == 2
        assert responses[1]["result"] == {}

        # 3. tools/list
        assert responses[2]["id"] == 3
        tool_names = {t["name"] for t in responses[2]["result"]["tools"]}
        assert "ctx_remember" in tool_names
        assert "ctx_rollback_expertise" not in tool_names

        # 4. tools/call ctx_remember
        assert responses[3]["id"] == 4
        assert responses[3]["result"]["isError"] is False
        rem_payload = json.loads(responses[3]["result"]["content"][0]["text"])
        assert rem_payload["ok"] is True

        # 5. tools/call ctx_search_memory
        assert responses[4]["id"] == 5
        search_payload = json.loads(responses[4]["result"]["content"][0]["text"])
        assert search_payload["ok"] is True
        assert len(search_payload["data"]) == 1

        # 6. unknown method -> -32601
        assert responses[5]["id"] == 6
        assert responses[5]["error"]["code"] == -32601

        # 7. parse error -> -32700
        assert responses[6]["id"] is None
        assert responses[6]["error"]["code"] == -32700

    async def test_register_with_mcp_server_helper(self):
        engine = _make_engine()
        ident = AgentIdentity(user_id="u1", agent_id="a1", role=AgentRole.READER)
        bridge = MCPToolBridge(engine.toolbox, ident, preset=ToolPreset.READER)

        handlers = {}

        class _FakeMCPServer:
            def list_tools(self):
                def _dec(fn):
                    handlers["list"] = fn
                    return fn
                return _dec

            def call_tool(self):
                def _dec(fn):
                    handlers["call"] = fn
                    return fn
                return _dec

        bridge.register_with_mcp_server(_FakeMCPServer())
        tools = await handlers["list"]()
        assert any(t["name"] == "ctx_search_memories" for t in tools)
        content = await handlers["call"]("ctx_search_memories", {"query": "anything"})
        assert isinstance(content, list) and content[0]["type"] == "text"

    def test_cli_mcp_server_subcommand_parser(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "mcp-server",
                "--user-id",
                "tenant-1",
                "--agent-id",
                "orch-1",
                "--role",
                "orchestrator",
                "--preset",
                "orchestrator",
                "--project-id",
                "proj-9",
                "--team-id",
                "team-blue",
            ]
        )
        assert args.command == "mcp-server"
        assert args.user_id == "tenant-1"
        assert args.agent_id == "orch-1"
        assert args.role == "orchestrator"
        assert args.preset == "orchestrator"
        assert args.project_id == "proj-9"
        assert args.team_id == "team-blue"
