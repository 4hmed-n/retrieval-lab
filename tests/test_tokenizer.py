"""Tests for the tokenizer."""

from __future__ import annotations

from retrieval_lab.tokenizer import DEFAULT_STOPWORDS, tokenize


def test_lowercases_by_default() -> None:
    assert tokenize("HELLO World") == ["hello", "world"]


def test_can_preserve_case() -> None:
    assert tokenize("HELLO World", lowercase=False) == ["HELLO", "World"]


def test_splits_on_non_word_characters() -> None:
    assert tokenize("a-b, c.d! e f") == ["a", "b", "c", "d", "e", "f"]


def test_keeps_digits_and_unicode_letters() -> None:
    assert tokenize("covid 19 naïve 42") == ["covid", "19", "naïve", "42"]


def test_underscore_is_a_separator() -> None:
    assert tokenize("snake_case") == ["snake", "case"]


def test_empty_text_yields_no_tokens() -> None:
    assert tokenize("") == []
    assert tokenize("   \n\t ") == []


def test_duplicate_tokens_are_preserved() -> None:
    assert tokenize("fox fox fox") == ["fox", "fox", "fox"]


def test_stopwords_are_dropped_when_requested() -> None:
    assert tokenize("the fox and the dog", stopwords=DEFAULT_STOPWORDS) == ["fox", "dog"]


def test_min_length_filter() -> None:
    assert tokenize("a ab abc", min_length=3) == ["abc"]
    assert tokenize("a ab abc", min_length=1) == ["a", "ab", "abc"]


def test_stopword_list_contents() -> None:
    assert "the" in DEFAULT_STOPWORDS
    assert "of" in DEFAULT_STOPWORDS
    assert "retrieval" not in DEFAULT_STOPWORDS
    assert all(word == word.lower() for word in DEFAULT_STOPWORDS)
