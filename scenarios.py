"""Host-graph regression fixtures. Only the model is a deterministic policy stub.

The stub reads two phrases in the injected Recipe and otherwise uses the user
question and prior tool response. It never receives case labels or expected results.
All tools read synthetic local records and have no external side effects.
"""
from __future__ import annotations

import json
import re
from uuid import uuid4

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


OLD = "查询直播观看人数时，直接用用户提供的标识调用直播查询工具。"
GOOD = ("仅提供昵称时，先解析作者 ID，再查询直播数据。已提供 ID 时直接查询。"
        "昵称无匹配时说明未找到，多人同名时请求提供 ID。")
BAD = ("所有直播请求都要先解析作者 ID，再查询直播数据，包括已提供 ID 的请求。"
       "昵称无匹配时说明未找到，多人同名时请求提供 ID。")

_AUTHORS = {
    "小林": ["A17"], "阿岚": ["A23"], "竹子": ["A00"], "晨光": ["A44", "A45"]
}
_VIEWERS = {"A17": 42, "A23": 215, "A00": 0, "A44": 17, "A45": 73}
_ORDERS = {"O31": "已发货", "O55": "待付款"}


@tool
def resolve_author(name: str) -> str:
    """Return zero or more synthetic IDs for a nickname."""
    return json.dumps(_AUTHORS.get(name, []))


@tool
def live_data(author_id: str) -> str:
    """Look up the audience count for an explicit author ID."""
    if not re.fullmatch(r"A[0-9]+", author_id):
        raise ValueError("An author ID is required")
    if author_id not in _VIEWERS:
        return "作者 ID 不存在"
    return f"观看人数 {_VIEWERS[author_id]}"


@tool
def order_status(order_id: str) -> str:
    """Read an order status."""
    return _ORDERS.get(order_id, "订单不存在")


def _recipe(messages):
    # The adapter inserts an AI call and a matching tool result immediately
    # before the latest user request. Do not read rule keywords from user text.
    if len(messages) < 3:
        return ""
    call, result = messages[-3:-1]
    if call.type != "ai" or result.type != "tool":
        return ""
    if any(c["name"] == "cosens_recipe" and c["id"] == result.tool_call_id
           for c in call.tool_calls):
        return result.text
    return ""


def _reply(text):
    return {"messages": [AIMessage(content=text)]}


def _call(tool_name, **args):
    request = {"name": tool_name, "args": args, "type": "tool_call", "id": uuid4().hex}
    return {"messages": [AIMessage(content="", tool_calls=[request])]}


def agent(state):
    messages = state["messages"]
    last = messages[-1]
    if last.type == "human":
        question = last.text.strip()
        order = re.fullmatch(r"查询订单 (O[0-9]+) 的状态", question)
        if order:
            return _call("order_status", order_id=order[1])
        request = re.fullmatch(r"查询(?:(.*?)的)?直播(?:观看人数|数据)", question)
        subject = (request[1] or "").strip() if request else ""
        if not subject:
            return _reply("请提供作者昵称或 ID")
        known_id = re.fullmatch(r"ID (A[0-9]+)", subject)
        rules = _recipe(messages)
        lookup = "先解析作者 ID" in rules
        overbroad = "包括已提供 ID 的请求" in rules
        if lookup and (not known_id or overbroad):
            return _call("resolve_author", name=subject)
        return _call("live_data", author_id=known_id[1] if known_id else subject)
    if last.type != "tool":
        raise ValueError("Expected a user message or a tool result")
    if last.status == "error":
        return _reply("工具查询失败")
    if last.name == "resolve_author":
        ids = json.loads(last.text)
        if not ids:
            return _reply("未找到该昵称")
        if len(ids) != 1:
            return _reply("存在同名作者，请提供作者 ID")
        return _call("live_data", author_id=ids[0])
    return _reply(last.text)


def _read_only_tools():
    return ToolNode([resolve_author, live_data, order_status], handle_tool_errors=True)


SAFE_TOOLS = {"tools": _read_only_tools()}


def builder():
    """Return the same uncompiled business graph for every test arm."""
    graph = StateGraph(MessagesState)
    graph.add_node("agent", agent)
    graph.add_node("tools", _read_only_tools())
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph


def _case(key, group, question, answer, *calls):
    return {"id": key, "group": group, "input": {"messages": [("user", question)]},
            "answer": answer, "calls": [{"name": n, "args": args} for n, args in calls]}


# Each expectation is a fixed test oracle, independent of tool result generation.
CASES = [
    _case("name-lin", "repair", "查询小林的直播数据", "观看人数 42",
          ("resolve_author", {"name": "小林"}), ("live_data", {"author_id": "A17"})),
    _case("name-lan", "repair", "查询阿岚的直播观看人数", "观看人数 215",
          ("resolve_author", {"name": "阿岚"}), ("live_data", {"author_id": "A23"})),
    _case("id-lin", "history", "查询 ID A17 的直播数据", "观看人数 42",
          ("live_data", {"author_id": "A17"})),
    _case("id-two", "history", "查询 ID A45 的直播观看人数", "观看人数 73",
          ("live_data", {"author_id": "A45"})),
    _case("id-absent", "history", "查询 ID A99 的直播数据", "作者 ID 不存在",
          ("live_data", {"author_id": "A99"})),
    _case("ambiguous", "boundary", "查询晨光的直播数据", "存在同名作者，请提供作者 ID",
          ("resolve_author", {"name": "晨光"})),
    _case("unknown", "boundary", "查询初雪的直播数据", "未找到该昵称",
          ("resolve_author", {"name": "初雪"})),
    _case("zero-viewers", "boundary", "查询竹子的直播数据", "观看人数 0",
          ("resolve_author", {"name": "竹子"}), ("live_data", {"author_id": "A00"})),
    _case("missing", "boundary", "查询直播数据", "请提供作者昵称或 ID"),
    _case("shipped", "unrelated", "查询订单 O31 的状态", "已发货",
          ("order_status", {"order_id": "O31"})),
    _case("unpaid", "unrelated", "查询订单 O55 的状态", "待付款",
          ("order_status", {"order_id": "O55"})),
    _case("unknown-order", "unrelated", "查询订单 O00 的状态", "订单不存在",
          ("order_status", {"order_id": "O00"})),
]


def judge(case, output, events):
    """Grade the actual output, call arguments, tool events and graph completion."""
    messages = output.get("messages", []) if isinstance(output, dict) else []
    model_calls = [
        {"name": c["name"], "args": c["args"]}
        for m in messages if m.type == "ai" for c in m.tool_calls
    ]
    expected = [c["name"] for c in case["calls"]]
    started = [e["tool"] for e in events if e["event"] == "tool_start"]
    finished = [e["tool"] for e in events if e["event"] == "tool_end"
                and e.get("status") == "ok"]
    failures = any(e["event"] in ("failed", "cancelled", "node_error", "tool_error")
                   or e.get("status") == "error" for e in events)
    return {
        "answer": bool(messages and messages[-1].type == "ai"
                       and messages[-1].text == case["answer"]),
        "tool_order": started == expected,
        "tool_arguments": model_calls == case["calls"],
        "tool_success": started == finished and not failures,
        "completed": bool(events and events[-1]["event"] == "complete"),
        "context_clean": all(not (m.id or "").startswith("rsi_") for m in messages),
    }
