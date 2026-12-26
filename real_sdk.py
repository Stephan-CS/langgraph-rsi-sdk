"""LangGraph RSI V2. Import attach() for an existing graph. No requests on import.

The CLI never creates a CoSens execution. 'catalog' reads CoSens. 'ask' uses
a real model endpoint and local synthetic tools. --execution-id also fetches
an eligible Recipe and includes its instructions in the model request.
"""
from __future__ import annotations

import argparse
import json
import os
from contextlib import closing, nullcontext
from uuid import uuid4

from cosens.rsi import RSIClient
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from candidate import inspect_run
from langgraph_rsi import CoSensRSI, Recipe


def attach(builder, sdk, *, node="agent", **compile_options):
    """Accept an uncompiled graph and an existing RSIClient owned by the caller."""
    rsi = CoSensRSI(sdk, node=node)
    return rsi, rsi.compile(builder, **compile_options)


def _required(key):
    value = os.getenv(key, "").strip()
    if not value:
        raise ValueError(f"Missing {key}")
    return value


def cloud_client():
    """Close the returned cloud client at application shutdown."""
    region = _required("COSENS_REGION")
    if region not in ("CN", "US"):
        raise ValueError("COSENS_REGION must be CN or US")
    return RSIClient(region=region, api_key=_required("COSENS_API_KEY"),
                     virtual_user_id=os.getenv("COSENS_VIRTUAL_USER_ID") or None)


def build_chat_graph(model, tools):
    """Only needed when starting from a chat model instead of an existing builder."""
    tools = list(tools)
    model_with_tools = model.bind_tools(tools)

    def agent(state: MessagesState, config: RunnableConfig):
        # Pass all messages, including the temporary Recipe and actual tool results.
        reply = model_with_tools.invoke(state["messages"], config=config)
        return {"messages": [reply]}

    b = StateGraph(MessagesState)
    b.add_node("agent", agent)
    b.add_node("tools", ToolNode(tools))
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    b.add_edge("tools", "agent")
    return b


def preview(sdk, model, question, *, execution_id=None):
    """One isolated synthetic example. A preview never changes the host's version."""
    from scenarios import resolve_author, live_data, order_status
    builder = build_chat_graph(model, [resolve_author, live_data, order_status])
    rsi, graph = attach(builder, sdk)
    if execution_id is not None:
        job = inspect_run(sdk, execution_id)
        if not job["recipe"]:
            raise ValueError("No eligible Recipe for this execution. Inspect status and questions.")
        turn = rsi.pinned(Recipe(**job["recipe"]), replay=True)
    else:
        turn = rsi.turn()
    output = graph.invoke({"messages": [("user", question)]},
                          turn.config({"configurable": {"thread_id": uuid4().hex},
                                       "recursion_limit": 16}))
    return {"answer": output["messages"][-1].text,
            "tools": [e["tool"] for e in turn.events if e["event"] == "tool_start"],
            "status": turn.status, "recipe_version": turn.version, "injected": turn.injected}


def model_from_env():
    # Optional dependency for a Chat Completions-compatible endpoint.
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(model=_required("MODEL_ID"), api_key=_required("MODEL_API_KEY"),
                      base_url=_required("MODEL_BASE_URL"), use_responses_api=False,
                      timeout=60, max_retries=0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="cmd")
    commands.add_parser("check", help="Only check variable presence, no requests")
    commands.add_parser("catalog", help="Read CoSens Recipe IDs, no learning job")
    ask = commands.add_parser("ask", help="Send a test question to the configured model")
    ask.add_argument("question")
    ask.add_argument("--execution-id", help="Also send this CoSens method to the model")
    args = p.parse_args(argv)
    if args.cmd in (None, "check"):
        data = {"network_used": False,
                "cloud_env_present": bool(os.getenv("COSENS_API_KEY", "").strip())
                          and os.getenv("COSENS_REGION") in ("CN", "US"),
                "model_env_present": all(os.getenv(k, "").strip() for k in
                                         ("MODEL_ID", "MODEL_API_KEY", "MODEL_BASE_URL"))}
    elif args.cmd == "catalog":
        with closing(cloud_client()) as sdk:
            data = [{"recipe_id": row["recipe_id"], "active": row["active_version_id"]}
                    for row in sdk.recipe_list() if row.get("active_version_id")]
    else:
        if args.execution_id is not None and not args.execution_id.strip():
            p.error("Expected a nonempty execution ID")
        with (closing(cloud_client()) if args.execution_id else nullcontext(None)) as sdk:
            data = preview(sdk, model_from_env(), args.question, execution_id=args.execution_id)
    print(json.dumps(data, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
