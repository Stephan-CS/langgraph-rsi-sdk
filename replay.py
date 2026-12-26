"""Paired host-graph replay. No CoSens writes. Accept only trusted, isolated graph fixtures."""
from __future__ import annotations

import asyncio
import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode

from langgraph_rsi import CoSensRSI, NoRecipe, Recipe


def _digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class Trial:
    case: str
    group: str
    repeat: int
    base: dict
    candidate: dict


@dataclass(frozen=True)
class Comparison:
    baseline: Recipe | NoRecipe
    candidate: Recipe
    suite: str
    pairs: tuple[Trial, ...]
    required_groups: tuple[str, ...]

    def report(self):
        """Recalculate the gate on the original results. No user-provided pass flag."""
        lost, failed, gains, invalid = [], [], [], []
        groups = {}
        results = []
        calls = [Counter(), Counter()]
        seen = set()
        required = set(self.required_groups)
        if not self.pairs or not required:
            raise ValueError("Empty evaluation")
        for pair in self.pairs:
            key = (pair.case, pair.repeat)
            if key in seen:
                raise ValueError("Duplicate trial")
            seen.add(key)
            a, b = pair.base, pair.candidate
            index = {"case": pair.case, "repeat": pair.repeat}
            group = groups.setdefault(pair.group, {"count": 0, "base": 0, "candidate": 0})
            group["count"] += 1
            av, bv = a["checks"], b["checks"]
            comparable = (a["valid"] and b["valid"] and av.keys() == bv.keys()
                          and av and all(type(x) is bool for x in [*av.values(), *bv.values()]))
            if not comparable:
                invalid.append(index)
            prev = bool(a["valid"] and av and all(x is True for x in av.values()))
            now = bool(b["valid"] and bv and all(x is True for x in bv.values()))
            group["base"] += int(prev)
            group["candidate"] += int(now)
            if not now:
                failed.append(index)
            if comparable:
                lost_checks = sorted(k for k, value in av.items() if value and not bv[k])
                if lost_checks:
                    lost.append({**index, "checks": lost_checks})
                if not prev and now:
                    gains.append(index)
            for i, trace in enumerate((a,b)):
                calls[i].update(trace["tools"])
            results.append({**index, "group": pair.group, "base": a, "candidate": b})
        reasons = []
        if required - groups.keys():
            reasons.append("missing_groups")
        if invalid:
            reasons.append("incomplete_or_unverified")
        if lost:
            reasons.append("regression")
        if failed:
            reasons.append("mandatory_checks_failed")
        if not gains:
            reasons.append("no_demonstrated_gain")
        return {
            "suite": self.suite, "recipe_id": self.baseline.id,
            "base_version": self.baseline.version, "candidate_version": self.candidate.version,
            "base_digest": self.baseline.digest, "candidate_digest": self.candidate.digest,
            "gate": "reject" if reasons else "accept", "reasons": reasons,
            "total": len(results), "base_pass": sum(g["base"] for g in groups.values()),
            "candidate_pass": sum(g["candidate"] for g in groups.values()),
            "groups": groups, "gains": gains, "regressions": lost,
            "candidate_failures": failed, "invalid": invalid,
            "tool_counts": {"base": dict(calls[0]), "candidate": dict(calls[1])},
            "trials": results,
        }


class HostReplay:
    """Same control flow as the input builder. Explicitly replace every top-level ToolNode.

    The host must supply a test-only builder. It must also isolate any side effects in
    ordinary Python nodes, models, nested functions and routers. This is not a sandbox.
    """
    def __init__(self, builder, *, tools: dict, cases, judge, suite_id: str,
                 required_groups=("repair", "history", "boundary", "unrelated"),
                 node="agent", repeats=1, isolated=False):
        if isolated is not True:
            raise ValueError("Confirm a test-only graph with isolated external effects")
        if not isinstance(suite_id, str) or not suite_id.strip():
            raise ValueError("Provide a revision for the graph, data and evaluator")
        self._cases = deepcopy(list(cases))
        ids = [case["id"] for case in self._cases]
        self._groups = tuple(sorted(set(required_groups)))
        groups = {c["group"] for c in self._cases}
        if not ids or len(set(ids)) != len(ids) or not all(
            isinstance(x,str) and x.strip() for x in [*ids, *groups]
        ):
            raise ValueError("Require unique nonempty case IDs and named groups")
        if not self._groups or not set(self._groups).issubset(groups):
            raise ValueError("Required groups missing from the suite")
        if type(repeats) is not int or repeats < 1:
            raise ValueError("repeats must be positive")
        self._judge, self._repeats = judge, repeats
        self._adapter = CoSensRSI(None, node=node)
        self._graph = self._adapter.compile(builder, checkpointer=InMemorySaver())
        graph = self._graph
        targets = {k for k,p in graph.nodes.items() if isinstance(p.bound, ToolNode)}
        if any(p.subgraphs or p.cache_policy is not None for p in graph.nodes.values()):
            raise ValueError("Nested graphs and cached nodes require a dedicated replay fixture")
        if targets != set(tools):
            raise ValueError("Replace every top-level ToolNode with a test-only ToolNode")
        for name, safe in tools.items():
            orig = graph.nodes[name]
            if (not isinstance(safe, ToolNode) or safe is orig.bound
                    or set(safe.tools_by_name) != set(orig.bound.tools_by_name)):
                raise ValueError("Tool replacements must be independent with matching names")
            graph.nodes[name] = orig.copy({"bound":safe})
        graph.validate()
        self.suite = _digest({"revision":suite_id, "cases": self._cases, "repeats": repeats,
                              "required":self._groups,"target":node})
        self.size = repeats * len(self._cases)

    async def _one(self, snapshot, case):
        turn = self._adapter.pinned(snapshot, replay=True)
        thread = "replay-" + uuid4().hex
        checks, error = {}, None
        try:
            # Only inputs go to the agent, never labels, expected answers or candidate IDs.
            out = await self._graph.ainvoke(deepcopy(case["input"]), turn.config(
                {"configurable": {"thread_id": thread}, "recursion_limit": 40}))
            raw = self._judge(deepcopy(case), out, turn.events)
            if not isinstance(raw, dict) or not raw or not all(
                    isinstance(k,str) and k and type(v) is bool for k,v in raw.items()):
                raise ValueError("Every host check must return a verified boolean")
            checks = dict(raw)
            if turn.status != "complete" or turn.injected != isinstance(snapshot, Recipe):
                error = "IncompleteGraphOrMissingRecipe"
        except Exception as exc:
            error = type(exc).__name__
        finally:
            await self._graph.checkpointer.adelete_thread(thread)
        events = turn.events
        return {"valid":error is None, "error":error, "checks":checks, "status":turn.status,
                "nodes":[e["node"] for e in events if e["event"]=="node_start"],
                "tools":[e["tool"] for e in events if e["event"]=="tool_start"],
                "failures":[e for e in events if "error" in e or e.get("status")=="error"]}

    async def compare_async(self, baseline, candidate):
        if not isinstance(baseline,(Recipe, NoRecipe)) or not isinstance(candidate,Recipe):
            raise TypeError("Expected two pinned snapshots")
        if baseline.id != candidate.id or baseline.version == candidate.version:
            raise ValueError("Compare distinct versions of one Recipe")
        pairs = []
        for rep in range(self._repeats):
            for i,case in enumerate(self._cases):
                # Alternate execution order to reduce order bias. Each gets a fresh thread.
                if (rep+i)%2:
                    b = await self._one(candidate,case)
                    a = await self._one(baseline,case)
                else:
                    a = await self._one(baseline,case)
                    b = await self._one(candidate,case)
                pairs.append(Trial(case["id"],case["group"],rep+1,a,b))
        return Comparison(baseline,candidate,self.suite,tuple(pairs),self._groups)

    def compare(self, baseline, candidate):
        return asyncio.run(self.compare_async(baseline,candidate))
