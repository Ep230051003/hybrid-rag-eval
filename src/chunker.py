from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf

# Silence harmless C-level font stream warnings from mPDF-generated PDFs (e.g., OWASP)
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)

DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ")


@dataclass(frozen=True)
class ChunkConfig:
    name: str
    chunk_size_chars: int
    overlap_chars: int

    def __post_init__(self) -> None:
        if self.chunk_size_chars <= 0:
            raise ValueError("chunk_size_chars must be positive")
        if self.overlap_chars < 0 or self.overlap_chars >= self.chunk_size_chars:
            raise ValueError("overlap_chars must be >= 0 and < chunk_size_chars")


PRESET_CONFIGS: dict[str, ChunkConfig] = {
    "size256_overlap32": ChunkConfig(
        name="size256_overlap32",
        chunk_size_chars=1024,
        overlap_chars=128,
    ),
    "size512_overlap64": ChunkConfig(
        name="size512_overlap64",
        chunk_size_chars=2048,
        overlap_chars=256,
    ),
}


@dataclass(frozen=True)
class DocumentChunk:
    doc_name: str
    page_number: int
    chunk_index: int
    chunk_config: str
    content: str
    token_count: int


def estimate_tokens(text: str) -> int:
    """Fast, dependency-free token estimate (~4 chars/token for English technical text)."""
    return max(1, round(len(text) / 4))


def clean_page_text(raw_text: str) -> str:
    """Normalize PDF artifacts while preserving exact IDs (e.g., LLM08:2025, NISTAML.015)."""
    # PostgreSQL TEXT columns reject NUL bytes
    text = raw_text.replace("\x00", "")
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin hyphenated words split across PDF line wraps (letter-\nletter)
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)
    # Collapse horizontal whitespace while keeping paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _split_into_atoms(text: str, max_len: int, separators: tuple[str, ...]) -> list[str]:
    """Recursively split oversized text along the coarsest available boundary."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_len:
        return [text]

    if not separators:
        return [text[i : i + max_len] for i in range(0, len(text), max_len)]

    sep = separators[0]
    next_seps = separators[1:]
    if sep not in text:
        return _split_into_atoms(text, max_len, next_seps)

    parts = text.split(sep)
    atoms: list[str] = []
    for idx, part in enumerate(parts):
        # Preserve period when splitting on sentence boundaries
        piece = f"{part}." if (sep == ". " and idx < len(parts) - 1) else part
        piece = piece.strip()
        if not piece:
            continue
        if len(piece) <= max_len:
            atoms.append(piece)
        else:
            atoms.extend(_split_into_atoms(piece, max_len, next_seps))
    return atoms


def _extract_overlap_tail(text: str, overlap_chars: int) -> str:
    """Return up to overlap_chars from the end of text, snapped to a clean word boundary."""
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    tail = text[-overlap_chars:]
    space_idx = tail.find(" ")
    if 0 < space_idx < len(tail) - 1:
        tail = tail[space_idx + 1 :]
    return tail.strip()


def recursive_split_text(text: str, config: ChunkConfig) -> list[str]:
    """Split a single page's cleaned text into overlapping chunks <= chunk_size_chars."""
    cleaned = clean_page_text(text)
    if not cleaned:
        return []
    if len(cleaned) <= config.chunk_size_chars:
        return [cleaned]

    atoms = _split_into_atoms(cleaned, config.chunk_size_chars, DEFAULT_SEPARATORS)
    chunks: list[str] = []
    current = ""

    for atom in atoms:
        if not current:
            current = atom
            continue

        candidate = f"{current} {atom}"
        if len(candidate) <= config.chunk_size_chars:
            current = candidate
        else:
            chunks.append(current)
            tail = _extract_overlap_tail(current, config.overlap_chars)
            if tail and len(tail) + 1 + len(atom) <= config.chunk_size_chars:
                current = f"{tail} {atom}"
            else:
                current = atom

    if current:
        chunks.append(current)

    return chunks


def extract_pdf_chunks(
    pdf_path: Path,
    config: ChunkConfig,
    min_page_chars: int = 20,
) -> tuple[list[DocumentChunk], int]:
    """Extract page-aware chunks from a PDF. Returns (chunks, total_pages)."""
    chunks: list[DocumentChunk] = []
    doc_name = pdf_path.name

    with pymupdf.open(pdf_path) as doc:
        total_pages = len(doc)
        for page_idx, page in enumerate(doc):
            page_number = page_idx + 1  # 1-indexed to match PDF viewer citations
            raw_text = page.get_text("text")
            cleaned = clean_page_text(raw_text)
            if len(cleaned) < min_page_chars:
                continue

            page_texts = recursive_split_text(cleaned, config)
            for chunk_idx, content in enumerate(page_texts):
                chunks.append(
                    DocumentChunk(
                        doc_name=doc_name,
                        page_number=page_number,
                        chunk_index=chunk_idx,
                        chunk_config=config.name,
                        content=content,
                        token_count=estimate_tokens(content),
                    )
                )

    return chunks, total_pages