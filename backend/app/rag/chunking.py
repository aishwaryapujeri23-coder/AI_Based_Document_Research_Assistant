"""Structure-aware chunking.

Why not fixed-size splitting?
  * Chunks never cross a page boundary, so every citation points at exactly one page.
  * Headings start a new chunk and are carried as `section_title`, which is embedded with the
    text so a chunk like "Revenue rose 12%" still knows it came from "Risk Factors".
  * Splits happen on paragraph / sentence boundaries, not mid-sentence.
  * A short sentence-level overlap keeps facts that straddle a split retrievable.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.rag.extraction import PageText
from app.rag.text_utils import is_heading, word_count

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(])")


@dataclass(frozen=True)
class ChunkingConfig:
    target_words: int = 200
    max_words: int = 300
    overlap_words: int = 40
    min_words: int = 25


@dataclass(frozen=True)
class Chunk:
    chunk_index: int
    page_number: int
    section_title: str | None
    text: str
    word_count: int

    @property
    def embedding_text(self) -> str:
        """Text sent to the embedder: the section title gives the chunk its context."""
        return f"{self.section_title}\n{self.text}" if self.section_title else self.text


@dataclass(frozen=True)
class _Unit:
    text: str
    starts_block: bool  # True if it begins a new paragraph/line (join with newline)


def _join(units: Sequence[_Unit]) -> str:
    out = ""
    for i, unit in enumerate(units):
        out += unit.text if i == 0 else ("\n" if unit.starts_block else " ") + unit.text
    return out


class StructureAwareChunker:
    def __init__(self, config: ChunkingConfig | None = None) -> None:
        self.config = config or ChunkingConfig()
        # Leave room for the overlap so a chunk can never exceed max_words.
        self._unit_limit = self.config.max_words - self.config.overlap_words

    def chunk(self, pages: Sequence[PageText]) -> list[Chunk]:
        chunks: list[Chunk] = []
        heading: str | None = None
        for page in pages:
            drafts, heading = self._chunk_page(page.text, heading)
            for section, text in drafts:
                chunks.append(Chunk(len(chunks), page.page_number, section, text, word_count(text)))
        return chunks

    # -- internals ---------------------------------------------------------------------------

    def _chunk_page(self, text: str, heading: str | None) -> tuple[list[tuple[str | None, str]], str | None]:
        cfg = self.config
        out: list[tuple[str | None, str]] = []
        carried: list[_Unit] = []  # overlap from the previous chunk
        new: list[_Unit] = []

        def emit(final: bool) -> None:
            nonlocal carried, new
            if not new:
                return
            new_words = sum(word_count(u.text) for u in new)
            if (
                final and out and out[-1][0] == heading and new_words < cfg.min_words
                and word_count(out[-1][1]) + new_words <= cfg.max_words
            ):
                out[-1] = (heading, out[-1][1] + "\n" + _join(new))  # fold a tiny tail into the previous chunk
            else:
                out.append((heading, _join(carried + new)))
            carried = [] if final else self._overlap_tail(carried + new)
            new = []

        for block in (b for b in text.split("\n") if b.strip()):
            if is_heading(block):
                emit(final=True)
                carried = []
                heading = block.strip()
                continue
            for unit in self._split_block(block):
                used = sum(word_count(u.text) for u in carried + new)
                if new and used + word_count(unit.text) > cfg.target_words:
                    emit(final=False)
                new.append(unit)
        emit(final=True)
        return out, heading

    def _split_block(self, block: str) -> list[_Unit]:
        block = block.strip()
        if word_count(block) <= self._unit_limit:
            return [_Unit(block, True)]
        units: list[_Unit] = []
        for sentence in _SENTENCE_SPLIT.split(block):
            words = sentence.split()
            for start in range(0, len(words), self._unit_limit):  # hard-split only if one sentence is huge
                units.append(_Unit(" ".join(words[start:start + self._unit_limit]), not units))
        return units

    def _overlap_tail(self, units: list[_Unit]) -> list[_Unit]:
        tail: list[_Unit] = []
        total = 0
        for unit in reversed(units):
            total += word_count(unit.text)
            if total > self.config.overlap_words:
                break
            tail.insert(0, unit)
        return tail if len(tail) < len(units) else []
