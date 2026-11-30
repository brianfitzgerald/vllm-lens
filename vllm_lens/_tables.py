"""The steering-table registry of the API servers: each table's row count and current
version, and the requests in flight per version. Several API servers of one ``vllm serve``
(data parallel) share it through a JSON file under a lock."""

import contextlib
import fcntl
import json
import logging
import os
import time
from collections.abc import Generator
from typing import Any, TypedDict

from vllm_lens._helpers.types import SteeringVector

TABLES_ENV = "VLLM_LENS_TABLE_REGISTRY"
logger = logging.getLogger("vllm.lens")


class _State(TypedDict):
    """The registry: the next version, ``{name: [rows, version]}`` and
    ``{name: {version: requests}}``."""

    next: int
    tables: dict[str, list[int]]
    users: dict[str, dict[str, int]]


def _empty() -> _State:
    """A registry with no table; versions start at the clock, so a table registered again
    after a restart gets a new version."""
    return {"next": time.time_ns(), "tables": {}, "users": {}}


class TableRegistry:
    """The tables one engine client knows, in memory or in the file at ``path``."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path
        self._state = _empty()

    @contextlib.contextmanager
    def _locked(self) -> Generator[_State]:
        """The state, read and written back under an exclusive lock on the file."""
        if self.path is None:
            yield self._state
            return
        with open(self.path, "a+") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            text = handle.read()
            state = json.loads(text) if text else _empty()
            yield state
            handle.seek(0)
            handle.truncate()
            handle.write(json.dumps(state))

    def reserve(self) -> int:
        """A new version, unique across the API servers, for rows not yet published."""
        with self._locked() as state:
            state["next"] += 1
            return state["next"]

    def publish(self, name: str, rows: int, version: int) -> int | None:
        """Make ``version`` the current version of ``name``, after the workers hold it;
        return the old version to drop now, if no request uses it."""
        with self._locked() as state:
            old = state["tables"].get(name)
            state["tables"][name] = [rows, version]
            if old is None or old[1] == version or _users(state, name, old[1]):
                return None
            return old[1]

    def remove(self, name: str | None) -> list[tuple[str, int]]:
        """Unregister ``name`` (or every table); return the versions to drop now."""
        with self._locked() as state:
            names = list(state["tables"]) if name is None else [name]
            drop = []
            for key in names:
                entry = state["tables"].pop(key, None)
                if entry is not None and not _users(state, key, entry[1]):
                    drop.append((key, entry[1]))
            return drop

    def hold(self, vectors: list[SteeringVector] | None) -> None:
        """Check each table row of a request, stamp it with its table's current version
        and count the request as a user of that version."""
        rows = [v for v in vectors or () if v.table is not None]
        if not rows:
            return
        with self._locked() as state:
            for vector in rows:
                entry = state["tables"].get(vector.table)  # type: ignore[arg-type]
                if entry is None:
                    raise ValueError(
                        f"Steering table {vector.table!r} is not registered"
                    )
                if vector.row is None or vector.row >= entry[0]:
                    raise ValueError("Steering row is out of range")
            for vector in rows:
                vector.version = state["tables"][vector.table][1]  # type: ignore[index]
                users = state["users"].setdefault(vector.table, {})  # type: ignore[arg-type]
                key = str(vector.version)
                users[key] = users.get(key, 0) + 1

    def release(self, vectors: list[SteeringVector] | None) -> list[tuple[str, int]]:
        """End a request's use of its table versions; return the replaced versions no
        request uses any more, for the caller to drop on the workers."""
        rows = [v for v in vectors or () if v.table is not None]
        if not rows:
            return []
        drop = []
        with self._locked() as state:
            for vector in rows:
                name, version = vector.table, vector.version
                users = state["users"].get(name, {})  # type: ignore[arg-type]
                count = users.get(str(version), 0) - 1
                if count > 0:
                    users[str(version)] = count
                    continue
                users.pop(str(version), None)
                if not users:
                    state["users"].pop(name, None)  # type: ignore[arg-type]
                current = state["tables"].get(name)  # type: ignore[arg-type]
                if current is None or current[1] != version:
                    drop.append((name, version))
        return drop  # type: ignore[return-value]

    def in_use(self) -> dict[tuple[str, int], int]:
        """The requests in flight per table version (testing)."""
        with self._locked() as state:
            return {
                (name, int(version)): count
                for name, users in state["users"].items()
                for version, count in users.items()
            }


def _users(state: _State, name: str, version: int) -> int:
    """The requests in flight on one version of ``name``."""
    return state["users"].get(name, {}).get(str(version), 0)


def table_registry(engine: Any) -> TableRegistry:
    """The registry of an ``LLM`` or ``AsyncLLM``: in memory for one API server, in the
    file of ``VLLM_LENS_TABLE_REGISTRY`` for several."""
    registry = getattr(engine, "_lens_tables", None)
    if registry is None:
        path = os.environ.get(TABLES_ENV)
        shared = getattr(engine, "_client_count", 1) > 1
        if shared and not path:
            logger.warning(
                "vllm-lens: %s is not set, so each API server knows only the steering "
                "tables registered through it",
                TABLES_ENV,
            )
        registry = engine._lens_tables = TableRegistry(path if shared else None)
    return registry
