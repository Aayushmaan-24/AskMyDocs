# AskMyDocs 📚

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Vector DB: Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-red)](https://qdrant.tech/)

**AskMyDocs** answers questions about your own documents with **enforced citations**: every sentence in an answer cites a source chunk, or the system says *"I cannot find this in the provided documents."* It combines hybrid retrieval (BM25 + dense vectors), cross-encoder reranking, per-request tracing, and a 40-question golden-set evaluation that scores retrieval deterministically.

It runs on modest hardware: embeddings, vector DB, BM25 and reranker are all local and CPU-only (developed on an 8 GB Chromebook). Only generation calls an API (Groq).

---

## 🚀 Features

*   **Hybrid retrieval (BM25 + dense):** keyword precision from BM25S plus semantic matching from BGE embeddings.
*   **Reciprocal Rank Fusion (RRF):** merges the two ranked lists without score normalization.
*   **Cross-encoder reranking:** re-scores the fused candidates with `ms-marco-MiniLM`.
*   **Citation enforcement:** the prompt requires `[SOURCE n]` tags and a validator checks every sentence has one.
*   **Measured quality:** hit@k and MRR for four retrieval variants, abstention accuracy on unanswerable questions, and a cross-model LLM judge for answer quality.
*   **Observability:** per-step latency, token counts and estimated cost per request, stored in SQLite and shown in a Streamlit dashboard.
*   **Multiple formats:** PDF, DOCX, TXT and Markdown, with upload and re-indexing from the UI.
*   **Persistent local storage:** Qdrant in local mode, no server needed.

---

## 📋 Table of Contents

- [Architecture](#-architecture)
- [Repository Structure](#-repository-structure)
- [Technology Stack](#-technology-stack)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Evaluation](#-evaluation)
- [Observability](#-observability)
- [Design Decisions](#-design-decisions)
- [Known Limitations](#-known-limitations)
- [CI/CD](#-cicd)
- [Roadmap](#-roadmap)
- [Troubleshooting](#-troubleshooting)

---

## 🏗 Architecture

<details open>
<summary><b>Pipeline</b></summary>

```mermaid
graph TD
    subgraph Ingestion
        A["Documents (PDF / DOCX / TXT / MD)"] --> B["Text extraction"]
        B --> C["Recursive chunking (512 chars)"]
    end

    subgraph Indexing
        C --> D1["BM25S index"]
        C --> D2["BGE-small embeddings"]
        D2 --> E["Qdrant (local)"]
    end

    subgraph Retrieval
        F["User query"] --> G1["BM25 top-10"]
        F --> G2["Vector top-10"]
        G1 & G2 --> H["RRF fusion"]
        H --> I["Cross-encoder rerank, top-5"]
    end

    subgraph Generation
        I --> J["Groq: qwen3.8-27b"]
        J --> K["Citation validation"]
    end

    K --> L["Streamlit UI"]
    K --> M["Trace to SQLite"]
    M --> N["Metrics dashboard"]
```
</details>

<details>
<summary><b>Request and evaluation flow</b></summary>

```mermaid
sequenceDiagram
    participant User
    participant Pipeline
    participant Retriever
    participant LLM
    participant Judge

    User->>Pipeline: Query
    Pipeline->>Retriever: BM25 + vector, RRF, rerank
    Retriever-->>Pipeline: top-5 chunks
    Pipeline->>LLM: Prompt with numbered [SOURCE n] blocks
    LLM-->>Pipeline: Answer with citations
    Pipeline->>Pipeline: Validate citations
    Pipeline-->>User: Answer + sources

    rect rgb(240, 240, 240)
    Note right of Judge: Offline evaluation
    Pipeline->>Judge: Answer + context + reference answer
    Judge-->>Pipeline: Correctness, faithfulness
    end
```
</details>

---

## 📂 Repository Structure

```text
.
├── app.py                        # Streamlit chat UI
├── src/
│   ├── ingestion.py              # loading, chunking strategies, de-duplication
│   ├── indexing.py               # embeddings, Qdrant index, BM25 index
│   ├── retrieval.py              # BM25 + vector search, RRF, cross-encoder rerank
│   ├── pipeline.py               # prompt, Groq call, citation parsing and validation
│   ├── observability.py          # per-step tracing, cost estimate, SQLite storage
│   ├── metrics.py                # p50/p95, cost totals, citation-rate drift
│   └── dashboard.py              # Streamlit observability dashboard
├── tests/
│   ├── golden/                   # golden set v2.1 (3 JSON files) + CHANGELOG.md
│   ├── eval_v2.py                # retrieval ablation, abstention, cross-model judge
│   ├── retrieval_metrics.py      # hit@k, MRR, evidence matching
│   ├── validate_golden.py        # checks every evidence quote against the index
│   ├── suggest_quotes.py         # diagnoses quotes that match no chunk
│   ├── analyze_v2.py             # error analysis over eval records
│   ├── baseline_v2_*.json        # frozen v2.0 results (before label corrections)
│   ├── v21_*.json                # v2.1 results reported below
│   ├── test_regression.py        # pytest regression checks on traced queries
│   └── eval_ragas.py             # v1 evaluation (superseded, kept for history)
├── data/                         # pdfs/, chunks/, qdrant/, traces.db (git-ignored)
├── .github/workflows/            # CI workflows (see CI/CD)
└── requirements.txt
```

---

## 🛠 Technology Stack

| Layer | Technology | Notes |
| :--- | :--- | :--- |
| **LLM** | Groq, `qwen/qwen3.8-27b` | temperature 0.1, `<think>` blocks stripped |
| **Embeddings** | FastEmbed, `BAAI/bge-small-en-v1.5` | 384-d, local |
| **Vector DB** | Qdrant (local persisted mode) | `qdrant-client` 1.18 |
| **Sparse search** | BM25S | pure Python |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | sentence-transformers |
| **Evaluation judge** | Groq, `openai/gpt-oss-120b` | different family from the generator |
| **Tracing** | SQLite | local, zero setup |
| **UI** | Streamlit, Plotly | chat UI and dashboard |

---

## ⚙️ Installation

**Prerequisites:** Python 3.11 and a [Groq API key](https://console.groq.com/).

```bash
git clone https://github.com/Aayushmaan-24/AskMyDocs.git
cd AskMyDocs
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then set GROQ_API_KEY in .env
```

The first run downloads about 130 MB (embedder) and 90 MB (reranker). Everything except generation runs on CPU. The reranker runs through PyTorch via sentence-transformers, so it uses a CUDA GPU automatically if your PyTorch build has one.

---

## 🔧 Configuration

<details>
<summary><b>Configurable parameters</b></summary>

| Parameter | Default | Location | Description |
| :--- | :--- | :--- | :--- |
| Chunk size | `512` chars | `ingestion.py` | Target length for text chunks |
| Chunk overlap | `64` | `ingestion.py` | Used by the fixed splitter only; the recursive splitter accepts it but does not apply it (see Known Limitations) |
| Embedding model | `bge-small-en-v1.5` | `indexing.py` | Local vectorization |
| Reranker | `ms-marco-MiniLM-L-6-v2` | `retrieval.py` | Cross-encoder |
| `top_k` | `10` | `ask()` argument | Candidates retrieved from each index |
| `top_n` | `5` | `ask()` argument | Chunks sent to the LLM |
| RRF `k` | `60` | `retrieval.py` | Rank-fusion smoothing constant |
| `MODEL` | `qwen/qwen3.8-27b` | `pipeline.py` | Generator |
| `max_tokens` | `800` | `pipeline.py` | Kept low for free-tier output limits |
| `PRICING` | placeholder prices | `observability.py` | Used for cost estimates; verify before quoting |

</details>

---

## 📖 Usage

```bash
# 1. add documents (pdf, docx, txt, md) to data/pdfs/, then build the indexes
python -m src.ingestion
python -m src.indexing

# 2. chat UI (documents can also be uploaded from the sidebar)
streamlit run app.py
```

Ask a question from Python, without the UI:

```bash
python3 -c "from src.pipeline import ask, print_result; print_result(ask('Your question here'))"
```

Add more documents any time: drop them in `data/pdfs/` and re-run the two commands above.

---

## 📊 Evaluation

The golden set (v2.1) has **40 questions over 5 documents**: two research papers, a privacy policy, an IP-camera manual, and a 30-page excerpt of Amazon's 2025 annual report. The mix is 15 factual, 10 multi-hop, 5 numeric and 10 unanswerable (6 near-miss, where the topic is in the documents but the fact is not, and 4 out-of-domain).

Every answerable question carries evidence quotes that are machine-validated against the indexed chunks, so **retrieval is scored deterministically** (hit@k, MRR). An LLM judge is used only for answer quality, and it is a different model family from the generator.

### Retrieval (top 5 chunks, 30 answerable questions)

| System | hit@1 | hit@3 | hit@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| Vector only | 0.33 | 0.57 | 0.67 | 0.66 |
| BM25 only | 0.43 | 0.73 | 0.80 | 0.78 |
| Hybrid (RRF) | 0.40 | 0.67 | 0.80 | 0.73 |
| **Hybrid + cross-encoder rerank** | 0.43 | 0.77 | **0.87** | 0.77 |

hit@k counts a question only if *all* its evidence passages are in the top k; MRR uses the first relevant chunk.

### End to end

| Metric | Result |
| :--- | :--- |
| Correct abstention on unanswerable questions | **10/10** (6 near-miss, 4 out-of-domain) |
| False refusals on answerable questions | 1/30 |
| Judge correctness / faithfulness | 0.88 / 0.98 |
| Required-fact string check (numbers, names) | 23/24 |
| Citation rate on answered questions | 100% |

By question type (hybrid + rerank, hit@5): factual 15/15, numeric 5/5, multi-hop 6/10.

### What the evaluation found

*   **Retrieval, not generation, is the bottleneck.** When every evidence passage reached the LLM, mean correctness was 0.98 (n = 26). When it did not, 0.25 (n = 4). All four failures are multi-hop questions that need 2-3 separate passages.
*   **The cross-encoder adds the lift; plain fusion does not.** BM25 alone is a strong baseline here. RRF of BM25 and the weaker dense retriever only ties it at hit@5 and is worse at hit@3. Reranking recovers the gap.
*   **Failure causes seen directly in the chunks:** the recursive chunker splits some facts across chunk boundaries, and pypdf fuses math symbols (`Wq and Wv` is extracted as `towq andwv`), which keyword search cannot match.
*   **It refuses instead of guessing.** The one false refusal had BM25 retrieving all three needed passages while the fused and reranked lists dropped one; the model answered "cannot find" rather than inventing a result.

### Limits of this evaluation

*   **Small n.** One question is worth 3.3 points. Of the retriever comparisons, only hybrid + rerank vs vector-only (6 wins, 0 losses, exact sign test p = 0.03) is statistically solid. The edges over BM25 (3 wins, 1 loss) and RRF (2 wins, 0 losses) are not.
*   **Noise.** Judge correctness on one question moved by 0.5 between two identical runs; treat differences of about ±0.02 as noise.
*   **Authorship.** The golden set was written for this project, not taken from a public benchmark. Questions, reference answers and evidence quotes were drafted with LLM assistance from the extracted document text, and every evidence quote is validated against the index.
*   **One audited correction.** After the first full run, four labels were corrected (two over-specified reference answers, two evidence labels that were too narrow). The four genuine failures were left unchanged. See `tests/golden/CHANGELOG.md`; the unmodified v2.0 results are in `tests/baseline_v2_*.json`.
*   **Format vs correctness.** "Citation rate" is a format check (each sentence has a `[SOURCE n]` tag), not proof that the cited chunk supports the sentence. Support is measured separately by the judge's faithfulness score.
*   **Superseded v1.** The first evaluation (10 easy questions about a single document, scores near 0.96) is kept in `tests/eval_ragas.py` for history. Its source document is no longer available, so it cannot be re-run.

### Reproducing the evaluation

Place these files in `data/pdfs/` with exactly these names (evidence quotes are matched against pypdf's text of each file, and `validate_golden` flags any mismatch):

| File | Source |
| :--- | :--- |
| `attention_is_all_you_need.pdf` | arXiv 1706.03762 |
| `lora.pdf` | arXiv 2106.09685 |
| `nism_privacy_policy.pdf` | NISM privacy policy (2024) |
| `ip_camera_manual.pdf` | Speco Technologies IP Camera User Manual |
| `amazon_annual_report_excerpt.pdf` | PDF pages 30-59 of Amazon's 2025 Annual Report |

```bash
curl -L -o data/pdfs/attention_is_all_you_need.pdf https://arxiv.org/pdf/1706.03762
curl -L -o data/pdfs/lora.pdf https://arxiv.org/pdf/2106.09685
```

All five files are also committed in `eval_corpus/` (used by CI). They are third-party documents, included unmodified except the Amazon excerpt, and remain subject to their publishers' terms. Then:

```bash
python -m src.ingestion && python -m src.indexing
PYTHONPATH=. python -m tests.validate_golden              # every evidence quote must match a chunk
PYTHONPATH=. python -m tests.eval_v2 --smoke              # 8 questions, about 3 minutes
PYTHONPATH=. python -m tests.eval_v2                      # full 40, about 12 minutes on CPU
PYTHONPATH=. python -m tests.analyze_v2 tests/v21_records.json
```

---

## 📡 Observability

`src/observability.py` wraps the pipeline and records, per request: latency for each of six steps (BM25, vector search, RRF, rerank, generation, citation validation), prompt and completion tokens, estimated cost, citation rate and top rerank score. Traces go to `data/traces.db`; `src/metrics.py` computes p50/p95 latency, cost totals and citation-rate drift; `src/dashboard.py` charts them.

```bash
python3 -c "from src.observability import traced_ask; print(traced_ask('Your question here')['trace'])"
PYTHONPATH=. python -m src.metrics
PYTHONPATH=. streamlit run src/dashboard.py --server.port 8502
PYTHONPATH=. pytest tests/test_regression.py -v
```

Two caveats:

*   **Cold-start inflates latency.** The first request in a fresh Python process includes loading the embedding model and reranker. In one set of traces on a CPU-only laptop with a small corpus, the first request took 13.1 s and the next two took 1.3 s and 1.1 s. The dashboard currently counts the cold request; flagging it separately is on the roadmap.
*   **Cost is an estimate.** It is token counts multiplied by the `PRICING` table in `observability.py`, whose prices are placeholders. Verify them against current Groq pricing before quoting any figure (on the free tier the real cost is zero).

---

## 🧠 Design Decisions

*   **Hybrid retrieval.** Keyword search catches exact terms and numbers; dense search catches paraphrases. In this evaluation BM25 alone was a strong baseline, so the case for hybrid rests on the reranker, and it is reported that way above.
*   **RRF over score blending.** BM25 and cosine scores live on unrelated scales; rank-based fusion avoids normalizing them.
*   **Cross-encoder rerank.** It reads query and chunk together, which is more precise than comparing independent embeddings, but too slow to run over a whole corpus. It reranks about 20 candidates.
*   **Chunking.** On the five-document corpus, fixed-size gave 659 chunks (average 466 chars), recursive 618 (439) and sentence-based 529 (618). Recursive is the default. The choice was made on chunk shape and was not ablated against retrieval metrics.
*   **Local retrieval stack, hosted generator.** Everything except generation runs locally, so indexing costs nothing and works offline. Generation uses Groq for speed.
*   **Custom judge instead of RAGAS.** The RAGAS versions available at the time conflicted with the pinned LangChain stack and failed on import, so the judge is a short custom implementation with all prompts visible in `tests/eval_v2.py`. Retrieval and abstention are scored without any LLM; the judge only grades answer correctness and faithfulness.

---

## ⚠️ Known Limitations

*   Multi-hop retrieval is the weak spot (6/10 at hit@5).
*   The recursive splitter does not apply its `overlap` argument, so facts that straddle a chunk boundary can be split.
*   Text extraction is lossy: pypdf drops some ligatures (`fine-tuned` can become `ne tuned`), splits hyphenated words and fuses math symbols.
*   The generator is a reasoning model sampled at temperature 0.1, so answers vary slightly between runs.
*   Single user and local use only: no authentication or multi-tenancy, and it has been exercised on hundreds of chunks, not millions.

---

## 🔁 CI/CD

Two GitHub Actions workflows are present (`eval.yml`, `observability.yml`). Both were written against the original single-document corpus and are being migrated to golden v2.1, so treat them as not representative of the current evaluation until that lands. The plan is a retrieval-only gate on hit@5 and MRR (deterministic, no API key, no LLM noise) plus a small end-to-end abstention check.

---

## 🗺️ Roadmap

- [x] Hybrid retrieval (BM25 + dense) with RRF
- [x] Cross-encoder reranking
- [x] Citation enforcement and validation
- [x] Per-request tracing and metrics dashboard
- [x] Golden set v2.1 with hit@k / MRR ablation and cross-model judge
- [ ] Migrate CI to golden v2.1 (retrieval-only gate)
- [ ] Experiments against the frozen baseline, one variable at a time: larger `top_n`, query decomposition for multi-hop questions, PyMuPDF extraction with real chunk overlap, a stronger dense retriever
- [ ] Flag cold-start requests separately in observability metrics
- [ ] Docker support
- [ ] REST API
- [ ] Multi-user sessions in the UI

---

## ❓ Troubleshooting

*   **`ModuleNotFoundError`**: activate the virtual environment and run `pip install -r requirements.txt`.
*   **Empty index or no results**: check that documents are in `data/pdfs/` and that both `src.ingestion` and `src.indexing` have run.
*   **`model_not_found` from Groq**: your key may not expose the model. List what it can use with `Groq().models.list()` and set `MODEL` in `pipeline.py`.
*   **Groq `429` / output-tokens-per-minute errors**: free-tier limits. Lower `max_tokens` in `pipeline.py`; the evaluation script retries automatically.
*   **`QdrantClient has no attribute 'search'`**: you have a newer `qdrant-client`; this project uses `query_points` and pins `1.18.0`.
*   **`ImportError: sys.meta_path is None` at exit**: harmless Qdrant cleanup noise at interpreter shutdown.
*   **`ModuleNotFoundError: No module named 'src'` in Streamlit**: launch with `PYTHONPATH=.`.

---

## 🙏 Acknowledgements

*   [Groq](https://groq.com/) for fast LLM inference.
*   [Qdrant](https://qdrant.tech/) for the vector database.
*   [FastEmbed](https://github.com/qdrant/fastembed) for local embeddings.
*   [BM25S](https://github.com/xhluca/bm25s) for the BM25 implementation.