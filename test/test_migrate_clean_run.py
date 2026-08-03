"""ChengYuan Wu — COMP90024 individual extract (student ID 1733129).

``migrate_clean.run_cleanup`` with Elasticsearch mocked."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
_SERIAL = ROOT / "backend" / "weather_harvester" / "weather_data_serialization"
sys.path.insert(0, str(_SERIAL))

import migrate_clean  # noqa: E402


def test_run_cleanup_noop_when_index_missing():
    mock_es = MagicMock()
    mock_es.indices.exists.return_value = False
    with patch.object(migrate_clean, "elasticsearch_client", return_value=mock_es):
        out = migrate_clean.run_cleanup()
    assert out["status"] == "noop"
    assert out["deleted"] == 0
    assert out["marked_for_delete"] == 0


def test_run_cleanup_deletes_in_batches():
    mock_es = MagicMock()
    mock_es.indices.exists.return_value = True

    bad = {"_id": "a", "_source": {"weather": {"condition": "unknown"}}}
    good = {"_id": "b", "_source": {"weather": {"condition": "clear"}}}

    def fake_scan(*_args, **_kwargs):
        yield bad
        yield good

    bulk_calls: list = []

    def fake_bulk(es, actions, **_kwargs):
        bulk_calls.append(list(actions))
        return len(actions), []

    with (
        patch.object(migrate_clean, "elasticsearch_client", return_value=mock_es),
        patch.object(migrate_clean, "scan", side_effect=fake_scan),
        patch.object(migrate_clean, "bulk", side_effect=fake_bulk),
    ):
        out = migrate_clean.run_cleanup()

    assert out["scanned"] == 2
    assert out["marked_for_delete"] == 1
    assert out["deleted"] == 1
    assert bulk_calls and bulk_calls[0][0]["_op_type"] == "delete"
