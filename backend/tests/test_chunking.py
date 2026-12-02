import re

from app.rag.chunking import Chunk, ChunkingConfig, StructureAwareChunker
from app.rag.extraction import PageText


def sentences(n: int, prefix: str = "Sentence") -> str:
    """n distinct ~8-word sentences, so overlap and coverage can be checked precisely."""
    return " ".join(f"{prefix} number {i} describes one distinct operational fact today." for i in range(n))


CFG = ChunkingConfig(target_words=60, max_words=90, overlap_words=16, min_words=10)


class TestChunkBoundaries:
    def test_chunks_never_cross_pages(self):
        pages = [PageText(1, sentences(30, "Alpha")), PageText(2, sentences(30, "Beta"))]
        chunks = StructureAwareChunker(CFG).chunk(pages)
        assert {c.page_number for c in chunks} == {1, 2}
        assert all("Beta" not in c.text for c in chunks if c.page_number == 1)
        assert all("Alpha" not in c.text for c in chunks if c.page_number == 2)

    def test_chunk_size_limits_respected(self):
        chunks = StructureAwareChunker(CFG).chunk([PageText(1, sentences(80))])
        assert len(chunks) > 3
        assert all(c.word_count <= CFG.max_words for c in chunks)

    def test_single_giant_sentence_is_hard_split_within_max(self):
        giant = " ".join(f"w{i}" for i in range(500)) + "."
        chunks = StructureAwareChunker(CFG).chunk([PageText(1, giant)])
        assert len(chunks) > 1
        assert all(c.word_count <= CFG.max_words for c in chunks)

    def test_chunk_indexes_are_sequential_across_pages(self):
        pages = [PageText(1, sentences(20)), PageText(2, sentences(20))]
        chunks = StructureAwareChunker(CFG).chunk(pages)
        assert [c.chunk_index for c in chunks] == list(range(len(chunks)))

    def test_empty_pages_produce_no_chunks(self):
        assert StructureAwareChunker(CFG).chunk([PageText(1, ""), PageText(2, "  \n ")]) == []


class TestOverlapAndCoverage:
    def test_consecutive_chunks_share_overlap(self):
        chunks = StructureAwareChunker(CFG).chunk([PageText(1, sentences(40))])
        for prev, nxt in zip(chunks, chunks[1:]):
            last_sentence = re.split(r"(?<=\.)\s+", prev.text.strip())[-1]
            assert last_sentence in nxt.text, "last sentence of a chunk should reappear in the next one"

    def test_no_sentence_is_lost(self):
        text = sentences(40)
        chunks = StructureAwareChunker(CFG).chunk([PageText(1, text)])
        joined = " ".join(c.text for c in chunks)
        for i in range(40):
            assert f"Sentence number {i} describes" in joined

    def test_tiny_tail_is_merged_not_emitted_alone(self):
        chunks = StructureAwareChunker(CFG).chunk([PageText(1, sentences(8) + " Tail fact.")])
        assert all(c.word_count >= CFG.min_words for c in chunks)
        assert "Tail fact." in chunks[-1].text


class TestSectionsAndMetadata:
    def test_heading_becomes_section_title_and_is_not_in_body(self):
        text = "Risk Factors\n" + sentences(3)
        (chunk,) = StructureAwareChunker(CFG).chunk([PageText(3, text)])
        assert chunk.section_title == "Risk Factors"
        assert not chunk.text.startswith("Risk Factors")
        assert chunk.page_number == 3

    def test_section_carries_across_pages_until_next_heading(self):
        pages = [PageText(1, "Risk Factors\n" + sentences(3, "One")), PageText(2, sentences(3, "Two")),
                 PageText(3, "Outlook\n" + sentences(3, "Three"))]
        chunks = StructureAwareChunker(CFG).chunk(pages)
        assert [c.section_title for c in chunks] == ["Risk Factors", "Risk Factors", "Outlook"]

    def test_new_heading_starts_new_chunk_without_overlap_leak(self):
        text = sentences(3, "First") + "\nOutlook\n" + sentences(3, "Second")
        chunks = StructureAwareChunker(CFG).chunk([PageText(1, text)])
        assert len(chunks) == 2
        assert "Second" not in chunks[0].text and "First" not in chunks[1].text

    def test_embedding_text_includes_section_title(self):
        chunk = Chunk(0, 1, "Risk Factors", "Some body.", 2)
        assert chunk.embedding_text == "Risk Factors\nSome body."
        assert Chunk(0, 1, None, "Some body.", 2).embedding_text == "Some body."

    def test_table_rows_stay_intact_in_chunk_text(self):
        text = "Financial Results\nRevenue grew in the year.\nRevenue 4,210 3,650\nNet income 512 440"
        (chunk,) = StructureAwareChunker(CFG).chunk([PageText(2, text)])
        assert "Revenue 4,210 3,650" in chunk.text.split("\n")
