# SPEC.md

## Spec (verbatim from the playbook, prompt 4.3)

Build "retrieval-lab": a Python library + CLI that implements and benchmarks retrieval methods from scratch.
Stack: Python 3.11, numpy only for core math (no faiss/langchain/sklearn in core), pytest, uv or poetry, Typer for CLI.
Scope:
- Implement: BM25, TF-IDF cosine, dense retrieval (pluggable embedder interface; default sentence-transformers as optional extra), and hybrid fusion (RRF).
- Brute-force + simple HNSW-style or IVF index implemented by hand for the dense side.
- Eval module: Recall@k, MRR, nDCG@k over a JSONL dataset of queries + relevant doc ids.
- CLI: `retrieval-lab index <dir>`, `query "<text>"`, `eval <dataset.jsonl>` printing a comparison table.
- Include a small public dataset script (e.g. BEIR subset: scifact) and a results table in README.
Out of scope: LLM generation, web UI.
Acceptance: >85% test coverage on core; benchmark table in README comparing all methods with latency; type hints + ruff clean; GitHub Actions CI.
Write tests alongside each module. Flag any metric formula you're unsure about instead of guessing.

### Playbook note [R4] (required twist)

Playbook note [R4] (required twist, from the Mechanica and Du finds): "add an answerability eval. Include questions the corpus cannot answer and score whether the system declines. Report refusal precision and recall next to Recall@k. This is the same design problem as a chatbot builder: when to answer, when to decline."

---

## Implementation decisions (agent, not part of the verbatim spec)

These are the choices made where the spec above was ambiguous. Every one is
documented in code docstrings and in the README.

1. **Packaging**: `pyproject.toml` (hatchling), `src/` layout, extras `dense`
   (sentence-transformers) and `dev` (pytest / pytest-cov / ruff / mypy).
   Environment managed with `uv`.
2. **Core math**: numpy only. No faiss, langchain or sklearn imports anywhere in
   the package. `sentence-transformers` lives in `retrieval_lab.extras` only and
   is imported lazily; a test asserts no core module imports it.
3. **Default embedder**: a deterministic, dependency-free signed feature-hashing
   embedder, so the library and CI run with no model download.
4. **Dense indexes**: brute force (exact), hand-written HNSW-style graph index and
   hand-written IVF index.
5. **Metric definitions**: standard definitions, verified against primary sources
   (see README "Metrics" section and the docstrings in `retrieval_lab/metrics.py`).
6. **Answerability**: calibrated score-threshold refusal rule; refusal precision,
   refusal recall and the threshold are reported next to Recall@k.
7. **Dataset**: `scripts/fetch_scifact.py` downloads the public BEIR `scifact`
   zip into `data/downloads/` (git-ignored); a tiny sample corpus ships under
   `tests/data/` so tests and CI need no network.
