"""跨模块共享的数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class FileFingerprint:
    """用于增量判断的文件元信息。"""

    source: str
    sha256: str
    size: int
    mtime_ns: int


@dataclass(frozen=True, slots=True)
class Document:
    source: str
    text: str
    fingerprint: FileFingerprint


@dataclass(frozen=True, slots=True)
class SkippedFile:
    path: str
    reason: str


@dataclass(slots=True)
class LoadResult:
    documents: list[Document] = field(default_factory=list)
    skipped: list[SkippedFile] = field(default_factory=list)
    scanned_dirs: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class Chunk:
    id: str
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    text: str
    heading: str = ""


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass(frozen=True, slots=True)
class Citation:
    index: int
    source: str
    chunk_index: int
    start_char: int
    end_char: int
    score: float
    heading: str = ""


@dataclass(frozen=True, slots=True)
class RAGAnswer:
    answer: str
    sources: list[Citation] = field(default_factory=list)
    fallback: bool = False
    cited_indices: tuple[int, ...] = ()
    mode: str = "rag"


@dataclass(slots=True)
class IngestReport:
    added: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    chunks_added: int = 0
    chunks_removed: int = 0
    total_chunks: int = 0
    tables_added: int = 0
    tables_removed: int = 0
    total_tables: int = 0
    skipped_files: list[SkippedFile] = field(default_factory=list)

    @property
    def skipped(self) -> int:
        return len(self.skipped_files)
