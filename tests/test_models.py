from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from local_rag.models import Chunk, IngestReport, SkippedFile


def test_chunk_is_immutable() -> None:
    chunk = Chunk(id="abc", source="a.md", chunk_index=0, start_char=0, end_char=3, text="abc")

    with pytest.raises(FrozenInstanceError):
        chunk.text = "changed"  # type: ignore[misc]


def test_ingest_report_skipped_counts_skipped_files() -> None:
    report = IngestReport(
        skipped_files=[SkippedFile("a.bin", "二进制"), SkippedFile("b.txt", "过大")]
    )

    assert report.skipped == 2
