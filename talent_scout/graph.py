"""The LangGraph StateGraph: nodes, conditional edges and checkpointer."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from . import schemas
from .config import Settings
from .nodes import ScoutNodes
from .state import ScoutState

_ALLOWED_MSGPACK = [
    ("talent_scout.schemas", name)
    for name, value in vars(schemas).items()
    if isinstance(value, type) and issubclass(value, BaseModel)
]


def route_after_intake(state) -> str:
    return "clarify" if state.get("needs_clarification") else "plan_search"


def make_route_after_plan(settings: Settings):
    def route(state) -> str:
        return "approve_plan" if settings.enable_plan_approval else "fetch_postings"

    return route


def route_after_assessment(state) -> str:
    return "broaden_search" if state.get("needs_broadening") else "market_stats"


def build_graph(settings: Settings, store: BaseStore | None = None):
    """Compile the agent. A MemorySaver keeps paused threads resumable."""

    nodes = ScoutNodes(settings)
    builder = StateGraph(ScoutState)

    builder.add_node("load_preferences", nodes.load_preferences)
    builder.add_node("intake", nodes.intake)
    builder.add_node("clarify", nodes.clarify)
    builder.add_node("plan_search", nodes.plan_search)
    builder.add_node("approve_plan", nodes.approve_plan)
    builder.add_node("fetch_postings", nodes.fetch_postings)
    builder.add_node("assess_sufficiency", nodes.assess_sufficiency)
    builder.add_node("broaden_search", nodes.broaden_search)
    builder.add_node("market_stats", nodes.market_stats)
    builder.add_node("analyze_batch", nodes.analyze_batch)
    builder.add_node("write_brief", nodes.write_brief)
    builder.add_node("save_preferences", nodes.save_preferences)

    builder.add_edge(START, "load_preferences")
    builder.add_edge("load_preferences", "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    builder.add_edge("clarify", "plan_search")
    builder.add_conditional_edges(
        "plan_search",
        make_route_after_plan(settings),
        {"approve_plan": "approve_plan", "fetch_postings": "fetch_postings"},
    )
    builder.add_edge("approve_plan", "fetch_postings")
    builder.add_edge("fetch_postings", "assess_sufficiency")
    builder.add_conditional_edges(
        "assess_sufficiency",
        route_after_assessment,
        {"broaden_search": "broaden_search", "market_stats": "market_stats"},
    )
    builder.add_edge("broaden_search", "fetch_postings")
    builder.add_conditional_edges(
        "market_stats",
        nodes.route_batches,
        {"analyze_batch": "analyze_batch", "write_brief": "write_brief"},
    )
    builder.add_edge("analyze_batch", "write_brief")
    builder.add_edge("write_brief", "save_preferences")
    builder.add_edge("save_preferences", END)

    serde = JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MSGPACK)
    return builder.compile(
        checkpointer=MemorySaver(serde=serde),
        store=store if store is not None else InMemoryStore(),
    )
