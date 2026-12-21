"""
ctxforge CLI (M3).

Commands:
- validate-config: load + validate EngineConfig
- list-components: print registered component types (optionally after loading plugins)
- rebuild-indexes: rebuild memory/expertise vector indexes
"""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Optional, Sequence

from ctxforge.config.loader import load_config
from ctxforge.engine.factory import EngineFactory
from ctxforge.engine.registry import registry


def build_parser() -> argparse.ArgumentParser:
    # CLI name (kept short for ergonomics).
    parser = argparse.ArgumentParser(prog="ctxforge")
    sub = parser.add_subparsers(dest="command", required=True)

    p_validate = sub.add_parser("validate-config", help="Validate a config file (YAML/JSON)")
    p_validate.add_argument("path", help="Path to config file")
    p_validate.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")

    p_list = sub.add_parser("list-components", help="List registered components in the registry")
    p_list.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    p_list.add_argument(
        "--config",
        help="Optional config file; loads plugins before listing components",
    )

    p_rebuild = sub.add_parser("rebuild-indexes", help="Rebuild vector indexes from stores")
    p_rebuild.add_argument("path", help="Path to config file")
    p_rebuild.add_argument("--memory-user-id", help="User ID to rebuild memory index for")
    p_rebuild.add_argument("--expertise", action="store_true", help="Rebuild expertise indexes (all expertise)")
    p_rebuild.add_argument("--memory", action="store_true", help="Rebuild memory index (requires --memory-user-id)")

    p_mcp = sub.add_parser(
        "mcp-server",
        help="Start an MCP JSON-RPC stdio server exposing ctxforge agent tools",
    )
    p_mcp.add_argument("--config", help="Optional path to EngineConfig file (YAML/JSON)")
    p_mcp.add_argument("--user-id", default="default-user", help="Trusted tenant user_id for tool invocations")
    p_mcp.add_argument("--agent-id", default="mcp-agent", help="Logical agent_id for provenance")
    p_mcp.add_argument(
        "--role",
        default="worker",
        choices=["reader", "worker", "orchestrator", "evolver", "admin"],
        help="Agent role controlling permitted tools (default: worker)",
    )
    p_mcp.add_argument(
        "--preset",
        default="full",
        choices=["reader", "worker", "orchestrator", "evolver", "full"],
        help="Tool preset to expose (default: full, further filtered by --role)",
    )
    p_mcp.add_argument("--project-id", help="Optional project_id scope")
    p_mcp.add_argument("--team-id", help="Optional team_id blackboard namespace")
    p_mcp.add_argument("--session-id", help="Optional default session_id")

    return parser


def _registry_snapshot() -> dict:
    return {
        "llm_providers": registry.list_llm_providers(),
        "embedding_providers": registry.list_embedding_providers(),
        "session_stores": registry.list_session_stores(),
        "memory_stores": registry.list_memory_stores(),
        "expertise_stores": registry.list_expertise_stores(),
        "scoped_memory_stores": registry.list_scoped_memory_stores(),
        "skill_stores": registry.list_skill_stores(),
        "vector_stores": registry.list_vector_stores(),
        "graph_stores": registry.list_graph_stores(),
        "tokenizers": registry.list_tokenizers(),
        "expertise_retrievers": registry.list_expertise_retrievers(),
        "retrievers": registry.list_retrievers(),
        "condensers": registry.list_condensers(),
        # Backward-compatible alias.
        "compactors": registry.list_compactors(),
        "extractors": registry.list_extractors(),
        "middleware": registry.list_middleware(),
        "middleware_factories": registry.list_middleware_factories(),
        "rerankers": registry.list_rerankers(),
        "assemblers": registry.list_assemblers(),
    }


def cmd_list_components(as_json: bool = False, config_path: Optional[str] = None) -> int:
    # Optional: load plugins so registry includes user extensions.
    if config_path:
        cfg = load_config(file_path=config_path)
        # Load plugins into this CLI module's registry (can be monkeypatched in tests).
        factory = EngineFactory(component_registry=registry)
        factory._load_plugins(cfg)

    data = _registry_snapshot()
    if as_json:
        print(json.dumps(data, indent=2, sort_keys=True))
        return 0

    for k, v in data.items():
        print(f"{k}:")
        for item in sorted(v):
            print(f"  - {item}")
    return 0


def cmd_validate_config(path: str, as_json: bool = False) -> int:
    cfg = load_config(file_path=path)
    factory = EngineFactory()
    result = factory.validate_config(cfg)

    if as_json:
        print(json.dumps({"ok": result.ok, "errors": result.errors, "warnings": result.warnings}, indent=2))
        return 0 if result.ok else 1

    if result.ok:
        print("Config OK")
    else:
        print("Config INVALID:")
        for e in result.errors:
            print(f"- {e}")

    if result.warnings:
        print("Warnings:")
        for w in result.warnings:
            print(f"- {w}")

    return 0 if result.ok else 1


async def cmd_rebuild_indexes(
    path: str,
    memory_user_id: Optional[str],
    rebuild_expertise: bool,
    rebuild_memory: bool,
) -> int:
    cfg = load_config(file_path=path)
    factory = EngineFactory()
    engine = await factory.build(cfg)

    try:
        if rebuild_memory:
            if not memory_user_id:
                raise ValueError("--memory requires --memory-user-id")
            if engine.memory_indexer is None:
                raise ValueError("Memory indexer not configured (enable storage.memory.backend != memory)")
            items = await engine.memory_store.get_by_user(memory_user_id, limit=100000, include_inactive=True)
            await engine.memory_indexer.index_all(items, scope_id=memory_user_id)
            print(f"Rebuilt memory index for user_id={memory_user_id} (items={len(items)})")

        if rebuild_expertise:
            if engine.expertise_store is None or engine.expertise_indexer is None:
                raise ValueError("Expertise store/indexer not configured (enable expertise + expertise.vectorstore.backend != memory)")
            expertise_list = await engine.expertise_store.list_expertise(limit=100000)
            total = 0
            for exp in expertise_list:
                total += await engine.expertise_indexer.index_all(exp, only_active=False)
            print(f"Rebuilt expertise index (expertise={len(expertise_list)}, items={total})")

        if not rebuild_memory and not rebuild_expertise:
            print("Nothing to do. Use --memory and/or --expertise.")
            return 2

        return 0
    finally:
        await engine.close()


async def cmd_mcp_server(
    *,
    config_path: Optional[str],
    user_id: str,
    agent_id: str,
    role: str,
    preset: str,
    project_id: Optional[str],
    team_id: Optional[str],
    session_id: Optional[str],
) -> int:
    from ctxforge.core.agent_identity import AgentIdentity, AgentRole
    from ctxforge.tools.mcp_adapter import MCPToolBridge
    from ctxforge.tools.spec import ToolPreset

    if config_path:
        cfg = load_config(file_path=config_path)
        engine = await EngineFactory().build(cfg)
    else:
        engine = await EngineFactory.create_default()

    identity = AgentIdentity(
        user_id=user_id,
        agent_id=agent_id,
        role=AgentRole(role),
        project_id=project_id,
        team_id=team_id,
        session_id=session_id,
    )
    bridge = MCPToolBridge(
        toolbox=engine.toolbox,
        default_identity=identity,
        preset=ToolPreset(preset),
    )
    try:
        await bridge.run_stdio_server()
        return 0
    finally:
        await engine.close()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "list-components":
        return cmd_list_components(as_json=bool(args.json), config_path=getattr(args, "config", None))
    if args.command == "validate-config":
        return cmd_validate_config(path=args.path, as_json=bool(args.json))
    if args.command == "rebuild-indexes":
        return asyncio.run(
            cmd_rebuild_indexes(
                path=args.path,
                memory_user_id=args.memory_user_id,
                rebuild_expertise=bool(args.expertise),
                rebuild_memory=bool(args.memory),
            )
        )
    if args.command == "mcp-server":
        return asyncio.run(
            cmd_mcp_server(
                config_path=args.config,
                user_id=args.user_id,
                agent_id=args.agent_id,
                role=args.role,
                preset=args.preset,
                project_id=args.project_id,
                team_id=args.team_id,
                session_id=args.session_id,
            )
        )

    parser.print_help()
    return 2


