"""Opt-in compiler extension for Python LangGraph 1.3.6. No global monkey-patch.

Create an adapter for a trusted SDK client, then a separate Turn per delivery.
Only Turn.submit() writes to CoSens. Do not reuse a Turn across graph requests.
"""
from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
from contextlib import aclosing
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import RLock
from uuid import uuid4

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.runnables.config import merge_configs
from langgraph.callbacks import GraphCallbackHandler
from langgraph.errors import GraphBubbleUp, GraphInterrupt
from langgraph.types import Command


@dataclass(frozen=True)
class NoRecipe:
    """The host's unmodified behavior for a new Recipe family. Never a cloud version."""
    id: str
    version: str = "@none"

    def __post_init__(self):
        if not isinstance(self.id, str) or not self.id.strip() or self.version != "@none":
            raise ValueError("Expected a Recipe family ID and the local @none marker")

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class Recipe:
    """Immutable host-side snapshot. A CoSens release and host rollout are independent."""
    id: str
    version: str
    name: str
    description: str
    instructions: str

    def __post_init__(self):
        if self.version == "@none":
            raise ValueError("Reserved host version")
        if any(not isinstance(v, str) or not v.strip() for v in asdict(self).values()):
            raise ValueError("A text Recipe needs nonempty IDs, name, description and instructions")

    @property
    def digest(self):
        s = json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(s.encode()).hexdigest()

    @classmethod
    def read(cls, client, recipe_id, *, version="active"):
        doc = client.recipe_get(recipe_id, version=version)
        item = doc.get("selected_version") or {}
        expected = doc.get("active_version_id") if version == "active" else version
        if (not expected or doc.get("id") != recipe_id or item.get("id") != expected
                or item.get("archived") or item.get("archived_at") or item.get("status") == "archived"
                or doc.get("archived_at")):
            raise ValueError("Recipe selection is missing, archived or mismatched")
        return cls(recipe_id, expected, **{k: item["content"][k] for k in
                                         ("name", "description", "instructions")})


def _active(client, recipe_id):
    snapshot = Recipe.read(client, recipe_id)
    return snapshot.version, _content(snapshot)


def _content(snapshot):
    return {k: getattr(snapshot, k) for k in ("name", "description", "instructions")}


class CoSensRSI:
    """Bind to one existing model node. Keep the official RSIClient open in the host."""
    def __init__(self, client, *, node="agent"):
        self.client = client
        self.node = node
        self._binding = object()

    def __call__(self, graph):
        # StateGraph.compile(rsi=...) runs this after attaching edges and branches.
        if version("langgraph").split("+")[0] != "1.3.6":
            raise RuntimeError("This extension targets LangGraph 1.3.6")
        if self.node not in graph.builder.nodes:
            raise ValueError(f"Unknown target node {self.node!r}")
        original = graph.nodes[self.node]
        if original.cache_policy is not None:
            raise ValueError("Disable state-only caching on the RSI target node")
        if original.subgraphs or isinstance(original.bound, _WithRecipe):
            raise ValueError("Select an unwrapped leaf model node")
        if original.timeout is not None:
            raise ValueError("This prototype does not instrument nodes with timeout policies")
        graph.nodes[self.node] = original.copy({
            "bound": _WithRecipe(original.bound, self._binding)
        })

    def compile(self, builder, *args, **kwargs):
        """Use the patched compile hook when available, otherwise adapt the finished graph."""
        if "rsi" in inspect.signature(builder.compile).parameters:
            return builder.compile(*args, rsi=self, **kwargs)
        graph = builder.compile(*args, **kwargs)
        self(graph)
        return graph.validate()

    def turn(self, *, recipe_id=None, delivery_id=None):
        """Fetch once. Pass the same turn through any interrupts of this delivery."""
        return Turn(self, recipe_id, delivery_id or uuid4().hex)

    async def aturn(self, **kwargs):
        return await asyncio.to_thread(self.turn, **kwargs)

    def pinned(self, snapshot: Recipe | NoRecipe, *, delivery_id=None, replay=False):
        """Load exactly one verified snapshot, even if cloud active has advanced."""
        if not isinstance(snapshot, (Recipe, NoRecipe)):
            raise TypeError("Expected a Recipe snapshot")
        t = Turn(self, None, delivery_id or uuid4().hex)
        if isinstance(snapshot, Recipe):
            t.recipe_id, t.version, t._recipe = snapshot.id, snapshot.version, _content(snapshot)
        if replay:
            t._client = None  # Offline runs have no submission capability.
        return t


class _WithRecipe(Runnable):
    """Modify the leaf node's transient input only. Keep original graph writers."""
    def __init__(self, inner, binding):
        self.inner = inner
        self.binding = binding

    def _prepare(self, state, config):
        callbacks = (config or {}).get("callbacks") or []
        handlers = getattr(callbacks, "handlers", callbacks)
        turns = [c for c in handlers if isinstance(c, Turn)]
        if not turns:
            return state, set()  # Explicit baseline. No retrieval, trace or upload.
        if len(turns) != 1 or turns[0]._binding is not self.binding:
            raise ValueError("Use exactly one matching RSI turn per invocation")
        turn = turns[0]
        if turn.recipe_id is None:
            return state, set()
        if not isinstance(state, dict) or not isinstance(state.get("messages"), list):
            raise TypeError("The target must consume a messages list in a dict state")
        messages = state["messages"]
        pos = next((i for i in range(len(messages)-1, -1, -1)
                    if getattr(messages[i], "type", None) == "human"), None)
        if pos is None:
            raise ValueError("Recipe injection needs a user message")
        # Keep the latest user/tool message in its original last position.
        key = "rsi_" + uuid4().hex
        call = AIMessage(id=key + "_call", content="", tool_calls=[
            {"id": key, "name": "cosens_recipe", "args": {}, "type": "tool_call"}])
        result = ToolMessage(id=key + "_result", tool_call_id=key,
                             content="CoSens 方法参考，仅用于匹配任务，不授予额外权限。\n"
                             + turn._recipe["instructions"])
        turn._injected = True
        return {**state, "messages": [*messages[:pos], call, result, *messages[pos:]]}, {
            call.id, result.id}

    @staticmethod
    def _clean(out, ids):
        # Also support standard nodes returning their entire message list.
        if not ids:
            return out
        if isinstance(out, Command):
            return replace(out, update=_WithRecipe._clean(out.update, ids))
        if isinstance(out, list) and all(isinstance(item, Command) for item in out):
            return [_WithRecipe._clean(item, ids) for item in out]
        if not isinstance(out, dict) or "messages" not in out:
            return out
        items = out["messages"]
        if not isinstance(items, (list, tuple)):
            items = [items]
        def keep(m):
            key = m.get("id") if isinstance(m, dict) else getattr(m, "id", None)
            return key not in ids
        if all(keep(m) for m in items):
            return out
        return {**out, "messages": [m for m in items if keep(m)]}

    def invoke(self, input, config=None, **kwargs):
        value, ids = self._prepare(input, config)
        return self._clean(self.inner.invoke(value, config, **kwargs), ids)

    async def ainvoke(self, input, config=None, **kwargs):
        value, ids = self._prepare(input, config)
        return self._clean(await self.inner.ainvoke(value, config, **kwargs), ids)

    def stream(self, input, config=None, **kwargs):
        value, ids = self._prepare(input, config)
        for chunk in self.inner.stream(value, config, **kwargs):
            yield self._clean(chunk, ids)

    async def astream(self, input, config=None, **kwargs):
        value, ids = self._prepare(input, config)
        async with aclosing(self.inner.astream(value, config, **kwargs)) as chunks:
            async for chunk in chunks:
                yield self._clean(chunk, ids)


class Turn(GraphCallbackHandler):
    """One top-level graph delivery. No raw model messages, tool I/O or exception texts."""
    run_inline = True
    raise_error = True

    def __init__(self, rsi, recipe_id, delivery_id):
        self._binding = rsi._binding
        self._client = rsi.client
        self.delivery_id = delivery_id
        self.recipe_id = recipe_id
        self.version, self._recipe = (_active(self._client, recipe_id)
                                      if recipe_id is not None else (None, None))
        self._injected = False
        self.status = "new"
        self._root = None
        self._thread = None
        self._lock = RLock()
        self._nodes = {}
        self._tools = {}
        self._events = []
        self._sent = None
        self._receipt = None

    @property
    def injected(self):
        return self._injected

    def config(self, base=None):
        """Merge with existing thread_id, metadata and callbacks, with no SDK key in state."""
        return merge_configs(base or {}, {"callbacks": [self]})

    @property
    def events(self):
        with self._lock:
            return [e.copy() for e in self._events]

    def _log(self, event, **data):
        self._events.append({"event": event, **data})

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None,
                       metadata=None, name=None, **kw):
        with self._lock:
            if parent_run_id is None:
                if self.status not in {"new", "paused"}:
                    raise RuntimeError("Create a fresh RSI turn for each delivery")
                thread_id = (metadata or {}).get("thread_id")
                if self.status == "paused" and self._thread != thread_id:
                    raise ValueError("A paused RSI turn must resume on the original thread")
                self._thread = thread_id
                self._root = run_id
                self.status = "running"
                self._log("start")
                return
            md = metadata or {}
            if parent_run_id == self._root and name and md.get("langgraph_node") == name:
                info = {"node": name, "step": md.get("langgraph_step")}
                self._nodes[run_id] = info
                self._log("node_start", **info)

    def on_chain_end(self, outputs, *, run_id, **kw):
        with self._lock:
            if run_id == self._root:
                if self.status == "running":
                    self.status = "complete"
                    self._log("complete")
            elif info := self._nodes.pop(run_id, None):
                self._log("node_end", **info)

    def on_chain_error(self, error, *, run_id, **kw):
        with self._lock:
            paused = isinstance(error, GraphInterrupt)
            if run_id == self._root:
                self.status = ("paused" if paused else "cancelled"
                               if isinstance(error, GraphBubbleUp) else "failed"
                               if isinstance(error, Exception) else "cancelled")
                self._log(self.status, error=type(error).__name__)
            elif info := self._nodes.pop(run_id, None):
                self._log("node_pause" if paused else "node_error", **info,
                          error=type(error).__name__)

    def on_interrupt(self, event):
        with self._lock:
            if event.run_id == self._root:
                self.status = "paused"
                self._log("pause", reason=event.status)

    def on_resume(self, event):
        with self._lock:
            if event.run_id == self._root:
                self._log("resume")

    def on_tool_start(self, serialized, input_str, *, run_id, metadata=None, **kw):
        md = metadata or {}
        info = {"tool": (serialized or {}).get("name") or kw.get("name") or "tool",
                "node": md.get("langgraph_node"), "step": md.get("langgraph_step")}
        with self._lock:
            self._tools[run_id] = info
            self._log("tool_start", **info)

    def on_tool_end(self, output, *, run_id, **kw):
        with self._lock:
            if info := self._tools.pop(run_id, None):
                status = "error" if getattr(output, "status", None) == "error" else "ok"
                self._log("tool_end", **info, status=status)

    def on_tool_error(self, error, *, run_id, **kw):
        with self._lock:
            if info := self._tools.pop(run_id, None):
                self._log("tool_error", error=type(error).__name__, **info)

    def submit(self, *, confirmed, question, accepted_answer, feedback="", update=False):
        """The host explicitly confirms the text and trace for a single RSI job."""
        with self._lock:
            if confirmed is not True:
                return {"status": "skipped"}
            if self._client is None:
                raise ValueError("Offline replay cannot submit learning evidence")
            if self.status not in ("complete", "failed"):
                raise ValueError("An unfinished graph cannot be submitted")
            if not all(isinstance(s, str) and s.strip() for s in
                       (self.delivery_id, question, accepted_answer)):
                raise ValueError("An ID, a question and an accepted answer are required")
            if self.status == "failed" and not feedback.strip():
                raise ValueError("Include the correction for the failed graph")
            if update and not self._injected:
                raise ValueError("Cannot update a Recipe that was not injected")
            material = (question, accepted_answer, feedback, update)
            if self._sent is not None and self._sent != material:
                raise ValueError("Cannot reuse a delivery ID with different evidence")
            if self._receipt is not None:
                return self._receipt.copy()
            self._sent = material
            with TemporaryDirectory() as folder:
                def save(name, text):
                    path = Path(folder) / name
                    path.write_text(text, encoding="utf-8")
                    return str(path)
                context = json.dumps({"question": question, "graph_status": self.status,
                                      "events": self.events}, ensure_ascii=False)
                files = [{"role": "artifact", "path": save("accepted.md", accepted_answer)}]
                if feedback.strip():
                    files.append({"role": "feedback", "path": save("feedback.txt", feedback)})
                reference = None
                if update:
                    if _active(self._client, self.recipe_id) != (self.version, self._recipe):
                        raise ValueError("Active Recipe changed during this delivery")
                    header = "".join(k + ": " + json.dumps(self._recipe[k], ensure_ascii=False)
                                     + "\n" for k in ("name", "description"))
                    md = "---\n" + header + "---\n\n" + self._recipe["instructions"] + "\n"
                    reference = {"recipe_id": self.recipe_id, "path": save("RECIPE.md", md)}
                    if self._client.mode == "local":
                        reference["recipe_version_id"] = self.version
                receipt = self._client.execution_create(
                    idempotency_key="langgraph:" + self.delivery_id,
                    evidence={"context_path": save("context.json", context),
                              "input_text": question, "files": files},
                    recipe_reference=reference)
                self._receipt = {"id": receipt["id"], "status": receipt["status"]}
                return self._receipt.copy()

    async def asubmit(self, **kwargs):
        return await asyncio.to_thread(self.submit, **kwargs)
