"""Local production routing. Never mutates the CoSens active pointer."""
from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from langgraph_rsi import NoRecipe, Recipe


@dataclass(frozen=True)
class Selection:
    revision: int
    recipe: Recipe | NoRecipe


class Conflict(RuntimeError):
    pass


class Channel:
    """One tenant / application / scenario per channel. The host controls its scope."""
    def __init__(self, database, scope):
        if not scope or not isinstance(scope, str) or not scope.strip():
            raise ValueError("A trusted application scope is required")
        if str(database) == ":memory:":
            raise ValueError("Use a persistent local path")
        self.file = Path(database)
        self.file.parent.mkdir(parents=True, exist_ok=True)
        self.scope = scope
        with self._txn() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS snapshots(
                scope TEXT NOT NULL, version TEXT NOT NULL, fingerprint TEXT NOT NULL,
                content TEXT NOT NULL, PRIMARY KEY(scope,version))""")
            db.execute("""CREATE TABLE IF NOT EXISTS history(
                scope TEXT NOT NULL, revision INTEGER NOT NULL, operation TEXT NOT NULL,
                active TEXT NOT NULL, considered TEXT NOT NULL, details TEXT NOT NULL,
                created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY(scope,revision))""")

    @contextmanager
    def _txn(self):
        db = sqlite3.connect(self.file, timeout=10, isolation_level=None)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def _save(self, db, recipe):
        if not isinstance(recipe, (NoRecipe, Recipe)):
            raise TypeError("Expected a Recipe snapshot")
        db.execute("INSERT OR IGNORE INTO snapshots VALUES(?,?,?,?)",
                   (self.scope, recipe.version, recipe.digest,
                    json.dumps(asdict(recipe), ensure_ascii=False)))
        if self._get(db, recipe.version) != recipe:
            raise Conflict("Same version refers to different content")

    def _get(self, db, version):
        row = db.execute("SELECT * FROM snapshots WHERE scope=? AND version=?",
                         (self.scope,version)).fetchone()
        if not row:
            raise Conflict("Snapshot unavailable")
        kind = NoRecipe if version == "@none" else Recipe
        recipe = kind(**json.loads(row["content"]))
        if recipe.version != version or recipe.digest != row["fingerprint"]:
            raise Conflict("Stored snapshot does not match its digest")
        return recipe

    def _active(self, db):
        row = db.execute("SELECT * FROM history WHERE scope=? ORDER BY revision DESC LIMIT 1",
                         (self.scope,)).fetchone()
        if not row:
            raise LookupError("Bootstrap this channel before use")
        return Selection(row["revision"],self._get(db,row["active"]))

    def _log(self, db, revision, operation, active, considered, details):
        db.execute("""INSERT INTO history(scope,revision,operation,active,considered,details)
                      VALUES(?,?,?,?,?,?)""", (self.scope,revision,operation,active,considered,
                                              json.dumps(details,ensure_ascii=False)))
        return self._active(db)

    def bootstrap(self, baseline):
        """Register an explicitly trusted production baseline once. Never overwrite."""
        with self._txn() as db:
            if db.execute("SELECT 1 FROM history WHERE scope=?",(self.scope,)).fetchone():
                raise Conflict("Channel already exists")
            self._save(db, baseline)
            return self._log(db,1,"bootstrap",baseline.version,baseline.version,{})

    def active(self):
        with self._txn() as db:
            return self._active(db)

    def turn(self, rsi, **kwargs):
        """Snapshot once for this delivery. No cloud activity during inference."""
        return rsi.pinned(self.active().recipe, **kwargs)

    def history(self):
        with self._txn() as db:
            rows = db.execute("SELECT * FROM history WHERE scope=? ORDER BY revision",
                              (self.scope,)).fetchall()
            return [{**dict(row),"details":json.loads(row["details"])} for row in rows]

    def _decide(self, expected, replay, comparison):
        # Never accept a user-supplied pass flag. Verify generation even after A → B → A.
        if (comparison.baseline != expected.recipe or comparison.suite != replay.suite
                or len(comparison.pairs) != replay.size):
            raise Conflict("Comparison and requested evaluation differ")
        report = comparison.report()
        candidate = comparison.candidate
        if candidate.id != expected.recipe.id:
            raise Conflict("Different Recipe IDs")
        with self._txn() as db:
            if self._active(db) != expected:
                raise Conflict("Baseline changed while comparing. Rerun against the current release")
            self._save(db,candidate)
            accept = report["gate"] == "accept"
            chosen = candidate if accept else expected.recipe
            summary = {k:v for k,v in report.items() if k not in ("trials",)}
            result = self._log(db,expected.revision+1,"promote" if accept else "reject",
                               chosen.version,candidate.version,summary)
        return result,report

    async def evaluate_async(self, replay, candidate):
        selected = await asyncio.to_thread(self.active)
        comparison = await replay.compare_async(selected.recipe,candidate)
        return await asyncio.to_thread(self._decide,selected,replay,comparison)

    def evaluate(self, replay, candidate):
        return asyncio.run(self.evaluate_async(replay,candidate))

    def evaluate_execution(self, replay, client, execution_id):
        """Use only an exact version from a fresh, complete SDK receipt."""
        from candidate import inspect_run
        receipt = inspect_run(client,execution_id)
        if (not receipt["recipe"] or receipt["test_status"] != "passed"
                or not receipt["published"] or receipt["questions"] or receipt["provisional"]):
            raise Conflict("No verified, published candidate")
        return self.evaluate(replay,Recipe(**receipt["recipe"]))

    def rollback(self, version, *, expected_revision, reason):
        """Return to a previously served snapshot within this host channel."""
        if not reason.strip():
            raise ValueError("Provide a rollback reason")
        with self._txn() as db:
            selected = self._active(db)
            if selected.revision != expected_revision:
                raise Conflict("Current release changed")
            if selected.recipe.version == version:
                raise Conflict("Already serving this version")
            if not db.execute("""SELECT 1 FROM history WHERE scope=? AND active=?
                               AND operation IN ('bootstrap','promote')""",
                              (self.scope,version)).fetchone():
                raise Conflict("Rollback requires a previously approved version")
            self._get(db,version)
            return self._log(db,expected_revision+1,"rollback",version,
                             selected.recipe.version,{"reason":reason})
