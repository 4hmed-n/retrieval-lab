"""
Comprehensive tests for retrieval-lab
Testing edge cases, different scenarios, and integration
"""

import pytest
import tempfile
import os
from pathlib import Path

from retrieval_lab.corpus import Document, load_corpus
from retrieval_lab.hybrid import reciprocal_rank_fusion
from retrieval_lab.query_expansion import expand_query


class TestHybridRetrieval:
    """Test hybrid retrieval and RRF."""

    def test_rrf_basic(self):
        list1 = ["doc1", "doc2", "doc3"]
        list2 = ["doc2", "doc3", "doc4"]
        fused = reciprocal_rank_fusion([list1, list2], k=60, top_k=3)
        assert len(fused) == 3
        # doc2 and doc3 should rank higher (in both lists)
        assert fused[0] in ["doc2", "doc3"]

    def test_rrf_empty_lists(self):
        fused = reciprocal_rank_fusion([], k=60, top_k=10)
        assert fused == []

    def test_rrf_single_list(self):
        list1 = ["doc1", "doc2"]
        fused = reciprocal_rank_fusion([list1], k=60, top_k=5)
        assert len(fused) == 2

    def test_rrf_many_lists(self):
        lists = [
            ["doc1", "doc2", "doc3"],
            ["doc2", "doc3", "doc4"],
            ["doc3", "doc4", "doc5"],
        ]
        fused = reciprocal_rank_fusion(lists, k=60, top_k=3)
        assert len(fused) == 3
        # doc3 should be highest (in all 3 lists)
        assert fused[0] == "doc3"


class TestQueryExpansion:
    """Test query expansion."""

    def test_basic_expansion(self):
        expanded = expand_query("fast car", max_expansions=2)
        assert len(expanded) >= 1  # At least original query
        assert "fast car" in expanded

    def test_no_expansion_needed(self):
        expanded = expand_query("xyz123", max_expansions=2)
        assert "xyz123" in expanded

    def test_expansion_preserves_original(self):
        expanded = expand_query("test query", max_expansions=5)
        assert "test query" in expanded


class TestCorpusLoading:
    """Test corpus loading from different formats."""

    def test_load_from_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create test files
            for i in range(3):
                with open(os.path.join(temp_dir, f"doc{i}.txt"), 'w') as f:
                    f.write(f"Document {i} content")

            docs = load_corpus(temp_dir)
            assert len(docs) == 3

    def test_load_empty_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            docs = load_corpus(temp_dir)
            assert len(docs) == 0

    def test_load_with_subdirectories(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create nested structure
            subdir = os.path.join(temp_dir, "subdir")
            os.makedirs(subdir)
            with open(os.path.join(subdir, "doc.txt"), 'w') as f:
                f.write("Nested document")

            docs = load_corpus(temp_dir)
            assert len(docs) == 1

    def test_load_ignores_non_text_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create mix of files
            with open(os.path.join(temp_dir, "doc.txt"), 'w') as f:
                f.write("Text document")
            with open(os.path.join(temp_dir, "image.jpg"), 'w') as f:
                f.write("fake image")

            docs = load_corpus(temp_dir)
            # Should only load .txt files
            assert len(docs) == 1


class TestDocument:
    """Test Document creation."""

    def test_create_document(self):
        doc = Document("doc1", "test content")
        assert doc.doc_id == "doc1"
        assert doc.text == "test content"

    def test_document_equality(self):
        doc1 = Document("doc1", "test")
        doc2 = Document("doc1", "test")
        assert doc1.doc_id == doc2.doc_id
        assert doc1.text == doc2.text
