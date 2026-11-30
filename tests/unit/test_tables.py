"""The steering-table registry, in memory and shared by API servers through a file."""

import multiprocessing
from pathlib import Path
from types import SimpleNamespace

import pytest

from vllm_lens._helpers.types import SteeringVector
from vllm_lens._tables import TABLES_ENV, TableRegistry, table_registry


@pytest.fixture(params=["memory", "file"])
def pair(request, tmp_path) -> tuple[TableRegistry, TableRegistry]:
    """Two API servers' registries: one object in memory, or two on one file."""
    if request.param == "memory":
        registry = TableRegistry()
        return registry, registry
    path = str(tmp_path / "tables.json")
    return TableRegistry(path), TableRegistry(path)


def _rows(row: int = 0) -> list[SteeringVector]:
    """One request's steering: row ``row`` of table ``t`` at layer 0."""
    return [SteeringVector(table="t", row=row, layer_indices=[0])]


def test_a_table_published_by_one_server_steers_through_the_other(pair):
    """A request through the second server finds the table and its version."""
    first, second = pair
    version = first.reserve()
    assert first.publish("t", 2, version) is None
    vectors = _rows(1)
    second.hold(vectors)
    assert vectors[0].version == version
    assert first.in_use() == {("t", version): 1}
    assert second.release(vectors) == []
    assert not first.in_use()


def test_a_replaced_version_is_dropped_by_its_last_user(pair):
    """A version replaced through one server while a request through the other uses it
    is dropped when that request ends."""
    first, second = pair
    old = first.reserve()
    first.publish("t", 2, old)
    vectors = _rows()
    second.hold(vectors)
    new = first.reserve()
    assert first.publish("t", 2, new) is None
    assert second.release(vectors) == [("t", old)]
    assert first.publish("t", 2, first.reserve()) == new


@pytest.mark.parametrize(
    ("row", "error"),
    [(0, "not registered"), (2, "out of range")],
    ids=["unknown-table", "row-out-of-range"],
)
def test_a_bad_row_is_refused_and_counts_no_user(pair, row, error):
    """An unknown table or a row past the table refuses the whole request."""
    first, second = pair
    if row:
        first.publish("t", 2, first.reserve())
    with pytest.raises(ValueError, match=error):
        second.hold([*_rows(), *_rows(row)] if row else _rows())
    assert not first.in_use()


def test_removal_drops_only_unused_versions(pair):
    """Removing a table drops its version unless a request uses it."""
    first, second = pair
    for name in ("t", "u"):
        first.publish(name, 1, first.reserve())
    vectors = _rows()
    second.hold(vectors)
    assert [name for name, _ in first.remove(None)] == ["u"]
    assert second.release(vectors) == [("t", vectors[0].version)]


def _cycle(path: str, out: str, rounds: int) -> None:
    """Reserve, publish, hold and release ``rounds`` times through one registry, and write
    the reserved versions to ``out``."""
    registry = TableRegistry(path)
    versions = []
    for _ in range(rounds):
        versions.append(registry.reserve())
        registry.publish("t", 1, versions[-1])
        vectors = _rows()
        registry.hold(vectors)
        registry.release(vectors)
    Path(out).write_text(" ".join(map(str, versions)))


def test_the_file_lock_serializes_api_servers(tmp_path):
    """Four processes that change the registry at once lose no reservation and no
    release."""
    path = str(tmp_path / "tables.json")
    outs = [str(tmp_path / f"{index}.txt") for index in range(4)]
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_cycle, args=(path, out, 200)) for out in outs]
    for process in processes:
        process.start()
    for process in processes:
        process.join(60)
        assert process.exitcode == 0
    versions = [int(v) for out in outs for v in Path(out).read_text().split()]
    assert len(set(versions)) == 800
    assert not TableRegistry(path).in_use()


@pytest.mark.parametrize(
    ("clients", "path", "shared"),
    [(1, False, False), (1, True, False), (2, True, True), (2, False, False)],
    ids=["one-server", "one-server-with-file", "two-servers", "two-servers-no-file"],
)
def test_the_engine_registry_is_shared_with_several_api_servers(
    monkeypatch, tmp_path, clients, path, shared
):
    """An engine client with several API servers uses the file; without the file, each
    server keeps its own registry."""
    file = str(tmp_path / "tables.json")
    if path:
        monkeypatch.setenv(TABLES_ENV, file)
    else:
        monkeypatch.delenv(TABLES_ENV, raising=False)
    engine = SimpleNamespace(_client_count=clients)
    registry = table_registry(engine)
    assert registry is table_registry(engine)
    assert registry.path == (file if shared else None)
