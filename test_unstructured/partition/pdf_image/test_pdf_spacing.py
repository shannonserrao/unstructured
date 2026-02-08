"""Tests for PDF text extraction spacing fixes.

These tests verify that the character-level space detection in
_extract_text_from_line_with_spacing correctly inserts spaces between words
when pdfminer's default word_margin-based detection fails (common in academic
papers with tight kerning).
"""

from __future__ import annotations

from unittest.mock import MagicMock, PropertyMock

import pytest

from unstructured.partition.pdf_image.pdfminer_processing import (
    _extract_text_from_line_with_spacing,
)
from unstructured.partition.pdf_image.pdf_image_utils import remove_control_characters


def _make_lt_char(text: str, x0: float, x1: float, width: float = None):
    """Create a mock LTChar with positional attributes."""
    from pdfminer.layout import LTChar

    char = MagicMock(spec=LTChar)
    char.get_text.return_value = text
    char.x0 = x0
    char.x1 = x1
    char.width = width if width is not None else (x1 - x0)
    char.height = 10.0
    # Mark it as an LTChar instance
    char.__class__ = LTChar
    return char


def _make_lt_anno(text: str):
    """Create a mock LTAnno (virtual character like space)."""
    from pdfminer.layout import LTAnno

    anno = MagicMock(spec=LTAnno)
    anno.get_text.return_value = text
    anno.__class__ = LTAnno
    return anno


def _make_text_line(chars):
    """Create a mock LTTextLine containing the given characters."""
    from pdfminer.layout import LTTextLine

    line = MagicMock(spec=LTTextLine)
    line.__iter__ = MagicMock(return_value=iter(chars))
    # get_text returns concatenation of all chars (pdfminer default behavior)
    line.get_text.return_value = "".join(c.get_text() for c in chars) + "\n"
    return line


class TestExtractTextFromLineWithSpacing:
    """Tests for _extract_text_from_line_with_spacing function."""

    def test_words_with_proper_gaps_get_spaces(self):
        """When characters have significant gaps between words, spaces should be inserted."""
        # Simulate "Hello World" where there's a gap between "Hello" and "World"
        # Each character is ~6 units wide, word gap is ~8 units (> 0.3 * 6 = 1.8)
        chars = [
            _make_lt_char("H", 0, 6, 6),
            _make_lt_char("e", 6, 12, 6),
            _make_lt_char("l", 12, 18, 6),
            _make_lt_char("l", 18, 24, 6),
            _make_lt_char("o", 24, 30, 6),
            # Gap of 8 units here (word boundary)
            _make_lt_char("W", 38, 44, 6),
            _make_lt_char("o", 44, 50, 6),
            _make_lt_char("r", 50, 56, 6),
            _make_lt_char("l", 56, 62, 6),
            _make_lt_char("d", 62, 68, 6),
        ]
        line = _make_text_line(chars)
        result = _extract_text_from_line_with_spacing(line)
        assert "Hello World" in result

    def test_tight_kerning_without_gaps_no_extra_spaces(self):
        """Characters with tight kerning (no gaps) should not get extra spaces."""
        # Simulate "Hello" with tight kerning (no gaps between chars)
        chars = [
            _make_lt_char("H", 0, 6, 6),
            _make_lt_char("e", 6, 12, 6),
            _make_lt_char("l", 12, 18, 6),
            _make_lt_char("l", 18, 24, 6),
            _make_lt_char("o", 24, 30, 6),
        ]
        line = _make_text_line(chars)
        result = _extract_text_from_line_with_spacing(line)
        assert result.strip() == "Hello"

    def test_preserves_existing_pdfminer_spaces(self):
        """LTAnno space characters from pdfminer should be preserved."""
        chars = [
            _make_lt_char("H", 0, 6, 6),
            _make_lt_char("i", 6, 12, 6),
            _make_lt_anno(" "),
            _make_lt_char("t", 20, 26, 6),
            _make_lt_char("o", 26, 32, 6),
        ]
        line = _make_text_line(chars)
        result = _extract_text_from_line_with_spacing(line)
        assert "Hi" in result
        assert "to" in result

    def test_academic_paper_tight_kerning(self):
        """Simulate academic paper text where words run together without spaces.

        This is the core bug scenario: LaTeX-generated PDFs often have character
        positions that are very close together, causing pdfminer to miss word boundaries.
        """
        # Simulate "the study" where chars are 5 units wide
        # but the gap between "the" and "study" is 2.5 units (> 0.3 * 5 = 1.5)
        chars = [
            _make_lt_char("t", 0, 5, 5),
            _make_lt_char("h", 5, 10, 5),
            _make_lt_char("e", 10, 15, 5),
            # Gap of 2.5 units (word boundary for our threshold)
            _make_lt_char("s", 17.5, 22.5, 5),
            _make_lt_char("t", 22.5, 27.5, 5),
            _make_lt_char("u", 27.5, 32.5, 5),
            _make_lt_char("d", 32.5, 37.5, 5),
            _make_lt_char("y", 37.5, 42.5, 5),
        ]
        line = _make_text_line(chars)
        result = _extract_text_from_line_with_spacing(line)
        assert "the study" in result

    def test_empty_line_returns_get_text(self):
        """Empty text lines should fall back to get_text()."""
        line = _make_text_line([])
        line.get_text.return_value = "\n"
        result = _extract_text_from_line_with_spacing(line)
        assert result == "\n"

    def test_trailing_newline_preserved(self):
        """The trailing newline from pdfminer's get_text() should be preserved."""
        chars = [_make_lt_char("A", 0, 6, 6)]
        line = _make_text_line(chars)
        result = _extract_text_from_line_with_spacing(line)
        assert result.endswith("\n")

    def test_no_duplicate_spaces_at_word_boundaries(self):
        """Should not insert a space if pdfminer already inserted one (LTAnno)."""
        chars = [
            _make_lt_char("a", 0, 6, 6),
            _make_lt_anno(" "),  # pdfminer already inserted a space
            _make_lt_char("b", 20, 26, 6),  # large gap, but space already present
        ]
        line = _make_text_line(chars)
        result = _extract_text_from_line_with_spacing(line)
        # Should have exactly one space between a and b, not two
        assert "a b" in result
        assert "a  b" not in result


class TestRemoveControlCharacters:
    """Tests for the enhanced remove_control_characters function."""

    def test_collapses_multiple_spaces(self):
        """Multiple consecutive spaces should be collapsed to one."""
        assert remove_control_characters("hello   world") == "hello world"

    def test_newline_to_space_and_collapse(self):
        """Newlines converted to spaces should be collapsed with adjacent spaces."""
        assert remove_control_characters("hello \n world") == "hello world"

    def test_strips_leading_trailing_whitespace(self):
        """Leading and trailing whitespace should be stripped."""
        assert remove_control_characters("  hello  ") == "hello"

    def test_tab_replacement(self):
        """Tabs should be replaced with spaces."""
        assert remove_control_characters("hello\tworld") == "hello world"

    def test_preserves_single_spaces(self):
        """Single spaces between words should be preserved."""
        assert remove_control_characters("hello world") == "hello world"

    def test_trailing_newline_from_pdfminer(self):
        """Trailing newline (common from LTTextLine.get_text()) should be handled."""
        result = remove_control_characters("some text\n")
        assert result == "some text"
