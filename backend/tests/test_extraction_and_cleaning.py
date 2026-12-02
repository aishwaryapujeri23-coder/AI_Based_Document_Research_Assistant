import pytest

from app.core.exceptions import DocumentProcessingError, DocumentValidationError
from app.rag.cleaning import clean_pages, reflow
from app.rag.extraction import PageText, extract_pdf
from tests.pdf_factory import make_pdf


class TestExtraction:
    def test_extracts_every_page_with_one_based_numbers(self, sample_pdf):
        doc = extract_pdf(sample_pdf)
        assert doc.page_count == 4
        assert [p.page_number for p in doc.pages] == [1, 2, 3, 4]
        assert "Supply chain disruption" in doc.pages[2].text
        assert "Supply chain disruption" not in doc.pages[0].text

    def test_pdf_metadata_is_captured(self, sample_pdf):
        doc = extract_pdf(sample_pdf)
        assert doc.metadata["Title"] == "ACME Annual Report 2025"
        assert doc.metadata["Author"] == "ACME Investor Relations"

    def test_corrupt_file_raises_processing_error(self):
        with pytest.raises(DocumentProcessingError):
            extract_pdf(b"%PDF-1.4 this is definitely not a real pdf body")

    def test_page_limit_enforced(self, sample_pdf):
        with pytest.raises(DocumentValidationError, match="limit"):
            extract_pdf(sample_pdf, max_pages=2)


class TestCleaning:
    def test_repeated_headers_and_page_numbers_removed(self, sample_pdf):
        cleaned = clean_pages(extract_pdf(sample_pdf).pages)
        for page in cleaned:
            assert "ACME Corp Annual Report 2025" not in page.text
            assert f"Page {page.page_number}" not in page.text

    def test_content_survives_cleaning_with_page_numbers_intact(self, sample_pdf):
        cleaned = clean_pages(extract_pdf(sample_pdf).pages)
        assert [p.page_number for p in cleaned] == [1, 2, 3, 4]
        assert "Supply chain disruption" in cleaned[2].text

    def test_wrapped_prose_is_reflowed_into_one_paragraph(self):
        lines = ["The company operates twelve", "factories across Europe and", "Asia today."]
        assert reflow(lines) == "The company operates twelve factories across Europe and Asia today."

    def test_table_rows_stay_on_their_own_lines(self):
        text = reflow(["Summary of results follows", "Revenue 4,210 3,650", "Net income 512 440"])
        assert text.split("\n") == ["Summary of results follows", "Revenue 4,210 3,650", "Net income 512 440"]

    def test_headings_are_separated_from_prose(self):
        text = reflow(["Risk Factors", "Supply chain disruption is a risk.", "It could delay shipments."])
        assert text.split("\n") == ["Risk Factors", "Supply chain disruption is a risk. It could delay shipments."]

    def test_mid_sentence_title_case_line_is_not_a_heading(self):
        text = reflow(["We sell products in", "Northern Europe", "and in Asia."])
        assert "\n" not in text

    def test_hyphenated_line_breaks_and_ligatures_are_repaired(self):
        pages = [PageText(1, "Manufac-\nturing costs rose; the ﬁnal figure was high.")] * 1
        cleaned = clean_pages(pages)
        assert "Manufacturing costs" in cleaned[0].text
        assert "final figure" in cleaned[0].text

    def test_short_documents_still_lose_bare_page_numbers(self):
        pages = [PageText(1, "Some text here.\n1"), PageText(2, "More text there.\nPage 2")]
        cleaned = clean_pages(pages)
        assert cleaned[0].text == "Some text here."
        assert cleaned[1].text == "More text there."

    def test_blank_pages_are_handled(self):
        assert clean_pages([PageText(1, ""), PageText(2, "   \n  ")])[0].text == ""


class TestTableHeaders:
    """Regression: 'Metric FY2025 FY2024' was mistaken for a section heading, splitting the table from its labels."""

    @pytest.mark.parametrize("line", ["Metric FY2025 FY2024", "Segment Q1 Q2 2024", "Region 2025 2024 Change", "Item FY25 FY24"])
    def test_column_headers_are_table_lines_not_headings(self, line):
        from app.rag.text_utils import is_heading, is_table_header, is_table_row
        assert is_table_header(line) and is_table_row(line) and not is_heading(line)

    @pytest.mark.parametrize("line", ["In fiscal 2025 and 2024 revenue", "Revenue grew in 2025 and 2024.", "Risk Factors", "Item 1A Risk Factors",
                                      "1.2 Revenue Growth", "Business Overview", "Notes to the 2025 Accounts"])
    def test_prose_and_real_headings_are_not_table_headers(self, line):
        from app.rag.text_utils import is_table_header
        assert not is_table_header(line)

    def test_numbered_and_item_headings_are_still_headings(self):
        from app.rag.text_utils import is_heading
        assert is_heading("Item 1A Risk Factors") and is_heading("1.2 Revenue Growth") and is_heading("Notes to the 2025 Accounts")

    def test_header_stays_in_the_chunk_with_its_rows_and_does_not_become_a_section(self):
        from app.rag.chunking import StructureAwareChunker
        page = ("Financial Highlights\nThe table summarises results in millions of dollars.\nMetric FY2025 FY2024\n"
                "Revenue 4,210 3,650\nNet income 512 440")
        chunks = StructureAwareChunker().chunk([PageText(2, page)])
        assert [c.section_title for c in chunks] == ["Financial Highlights"]
        lines = chunks[0].text.split("\n")
        assert "Metric FY2025 FY2024" in lines and lines.index("Metric FY2025 FY2024") < lines.index("Revenue 4,210 3,650")

    def test_prose_lines_with_one_number_are_not_split(self):
        assert "\n" not in reflow(["Revenue grew strongly in", "fiscal 2025 as demand rose."])

    def test_headings_that_contain_a_year_are_headings(self):
        from app.rag.text_utils import is_heading
        assert is_heading("Outlook for 2026") and is_heading("Notes to the 2025 Accounts")
        assert not is_heading("Revenue grew in 2025")  # prose fragment: still not a heading

    def test_known_limitation_prose_line_with_two_numbers_is_kept_as_its_own_line(self):
        """Documented in docs/rag.md: a wrapped prose line with >= 2 numbers looks like a table row. The text is preserved
        in the chunk (and embedded); only its line break differs."""
        text = reflow(["Revenue grew strongly in", "fiscal 2025 and 2024 as demand rose."])
        assert text.replace("\n", " ") == "Revenue grew strongly in fiscal 2025 and 2024 as demand rose."
