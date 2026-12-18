# AskMyDocs 📚

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Vector DB: Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant-red)](https://qdrant.tech/)

**AskMyDocs** answers questions about your own documents with **enforced citations**: every sentence in an answer cites a source chunk, or the system says *"I cannot find this in the provided documents."* It combines hybrid retrieval (BM25 + dense vectors), cross-encoder reranking, per-request tracing, and a 50-question evaluation over 1,000 arXiv papers that scores retrieval deterministically.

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
*   **Serverless ingestion on AWS:** uploads to S3 trigger a container Lambda that parses, chunks (LangChain) and embeds each document. It was run on 1,000 papers for about ₹2; see [Scale run](#scale-run-1000-documents-december-2026) and [docs/AWS_DEPLOY.md](docs/AWS_DEPLOY.md).
*   **Citation enforcement at output:** an answer with any uncited sentence is replaced by the abstention message.

---

## 📋 Table of Contents

- [Architecture](#-architecture)
- [Repository Structure](#-repository-structure)
- [Technology Stack](#-technology-stack)
- [Installation](#-installation)
- [Configuration](#-configuration)
- [Usage](#-usage)
- [Serverless ingestion (AWS)](#️-serverless-ingestion-aws)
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
├── eval/                         # 50-question arXiv evaluation: script, questions, results, corpus IDs
├── tests/
│   └── test_ingestion_lambda.py  # chunk overlap, PDF text cleanup, citation enforcement, Lambda chunk builder, Qdrant client reuse
├── ingest_lambda/                # AWS Lambda: handler, Dockerfile, image requirements
├── scripts/fetch_arxiv.py        # downloads the 1,000-paper arXiv corpus
├── template.yaml                 # AWS SAM stack: S3 bucket + ingestion Lambda
├── docs/AWS_DEPLOY.md            # step-by-step deploy, cost and teardown guide
├── screenshots/                  # evidence from the AWS run (account number blurred)
├── data/                         # corpus/, chunks/, qdrant/, traces.db (git-ignored)
├── .github/workflows/ci.yml      # unit tests, SAM template lint, Lambda image build + offline run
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
| Chunk overlap | `64` | `ingestion.py` | Characters shared by consecutive chunks (fixed and recursive splitters) |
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

## ☁️ Serverless ingestion (AWS)

```bash
sam build && sam deploy --guided                          # S3 bucket + ingestion Lambda
aws s3 sync data/corpus s3://<bucket>/raw/                # each upload triggers the Lambda
ASKMYDOCS_BUCKET=<bucket> PYTHONPATH=. python -m src.s3_sync   # pull chunks + embeddings, build local indexes
```

Full step-by-step guide, including installs, credentials, a 1,000-document corpus and teardown: [docs/AWS_DEPLOY.md](docs/AWS_DEPLOY.md).

<p align="center">
  <img src="screenshots/s3-event-notification-trigger.png" alt="S3 event notification: all object-create events under raw/ invoke the ingestion Lambda" width="900">
  <br>
  <em>The trigger: every object created under <code>raw/</code> in the bucket invokes the ingestion Lambda.</em>
</p>

### Scale run: 1,000 documents (December 2026)

1,000 recent arXiv cs.CL papers (1.6 GB of PDFs, fetched with `scripts/fetch_arxiv.py`) were uploaded to S3 and ingested by the Lambda, then pulled to a laptop and indexed. The stack was then torn down. The console screenshots below are from that run (account number and bucket name blurred).

| Measured | Result |
| :--- | :--- |
| Documents ingested | **1,000 / 1,000** |
| Unique chunks indexed | **195,917** (1.7 GB of chunk + embedding JSON in S3) |
| Lambda | arm64 container, 2 GB, 10 concurrent (account limit); typically 30–35 s per paper, slowest 298 s |
| Lambda compute used | ~81,000 GB-s, about 20% of Lambda's monthly always-free allowance |
| AWS cost | about ₹2 (≈ $0.02): S3 requests and storage plus ECR image storage, estimated from AWS's published ap-south-1 prices |
| Local sync + indexing | 11.5 min, 2.5 GB peak RAM; Qdrant 896 MB, BM25 302 MB |
| Query latency on 196k chunks | ~12 s for the first query in a process (model and index load), then 0.7–1.3 s including Groq (retrieval ~0.5 s) |

<p align="center">
  <img src="screenshots/s3-processed-1000-objects.png" alt="S3 processed/ folder: 1,000 objects, 1.7 GB" width="900">
  <br>
  <em>The result: <code>processed/</code> holds 1,000 objects (1.7 GB of chunks and embeddings), one per paper.</em>
</p>

**What broke and how it was fixed.** The first pass processed 530 of 1,000 papers. Lambda logs showed 462 out-of-memory kills, 6 `UnicodeEncodeError`s and 3 timeouts:

*   **Out of memory:** fastembed's default batch of 256 chunks needs more than 2 GB for attention on long inputs, so most papers with over ~100 chunks failed, small PDFs included. With a batch of 32 (`src/indexing.py`), the largest 44 MB paper peaked at about 0.8 GB in a local 2 GB container test; the Lambda logs below show 1.2–1.6 GB used, inside the 2 GB limit.
*   **Encoding:** pypdf emits split surrogate pairs for math symbols; they are now joined or replaced (`src/ingestion.py`, with a regression test).
*   **Slow PDFs:** image-heavy papers spend minutes in pypdf, so the timeout went from 180 s to 300 s.

<p align="center">
  <img src="screenshots/cloudwatch-lambda-report-logs.png" alt="CloudWatch REPORT log lines: 31-35 s per paper, 1.2-1.6 GB of 2 GB memory used" width="900">
  <br>
  <em>CloudWatch <code>REPORT</code> lines from the re-run: 31–35 s per paper, with 1.2–1.6 GB of the 2 GB memory used. That memory headroom comes from the embedding batch of 32.</em>
</p>

The 470 failed papers were re-triggered with in-place S3 copies, and the retry finished with **0 errors**.

<p align="center">
  <img src="screenshots/lambda-monitor-invocations-duration.png" alt="Lambda monitoring: invocations, duration, errors, throttles and concurrency across both runs" width="900">
  <br>
  <em>Both runs on the Lambda dashboard. The first (15:25–16:05) shows errors peaking at 25; the re-run (16:25–17:15) shows none. Concurrency stays at the account limit of 10, so the rest of the queue was throttled (peaking at 437) and waited its turn. Average duration is 35.5 s and the maximum is 298 s, just under the 300 s timeout.</em>
</p>

<p align="center">
  <img src="screenshots/lambda-async-events.png" alt="Lambda async events: 1,472 received, 471 dropped" width="900">
  <br>
  <em>Async events: 1,472 received (1,000 uploads, the 470 re-triggers and the smoke tests). The 471 dropped are the first run's failures, discarded rather than retried because the function allows 0 retries. Events waited up to 44 minutes in the queue behind the concurrency limit.</em>
</p>

**Cost guard.** The function never retries automatically, and the timeout is sized so that even if every document hung, Lambda would stay inside its always-free allowance.

---

## 📊 Evaluation

### 1,000-paper evaluation (December 2026)

50 questions over the full 195,917-chunk arXiv index, reproducible from this repo: the questions are in [`eval/golden_arxiv.json`](eval/golden_arxiv.json), the per-question results in [`eval/results_arxiv.json`](eval/results_arxiv.json), and the exact 1,000 papers in [`eval/corpus_ids.txt`](eval/corpus_ids.txt).

```bash
PYTHONPATH=. python -m eval.arxiv_eval run      # ~20 min on Groq's free tier; resumes if interrupted
PYTHONPATH=. python -m eval.arxiv_eval report   # reprint the tables from saved results
```

*   **40 answerable questions**, one per randomly sampled paper. `openai/gpt-oss-120b` drafted each question with a reference answer and an evidence quote; the script keeps a question only if the quote is verbatim in its source chunk. 11 of 40 were too vague for a 1,000-paper corpus ("according to the passage", reference-list titles) and were reworded or replaced by hand; each is marked `edited`.
*   **10 unanswerable questions:** 5 out-of-domain (general knowledge) and 5 near-miss: NLP-style questions about made-up models and benchmarks, checked by the script to appear nowhere in the corpus.
*   **Retrieval is scored without an LLM:** a hit is the source chunk, or any chunk containing the evidence quote, in the top 5. The generator is `qwen/qwen3.8-27b`; the judge is `gpt-oss-120b`, a different family.

| Retrieval (40 answerable, top 5) | hit@1 | hit@3 | hit@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| Vector only | 0.57 | 0.75 | 0.80 | 0.66 |
| BM25 only | 0.88 | 0.95 | 0.97 | 0.91 |
| Hybrid (RRF) | 0.85 | 0.93 | 0.95 | 0.89 |
| **Hybrid + cross-encoder rerank** | **0.95** | **0.97** | **1.00** | **0.96** |

| End to end | Result |
| :--- | :--- |
| Correct abstention | **10/10** (5 out-of-domain, 5 near-miss) |
| False refusals on answerable questions | 2/40 |
| Judge correctness / faithfulness (38 answered) | 0.96 / 1.00 |

**What it shows.**

*   **The reranker is the part that earns its place.** It beats vector-only clearly (hit@5: 8 wins, 0 losses, exact sign test p = 0.008; hit@1: 16 wins, 1 loss). Its edge over BM25 alone (hit@1: 3 wins, 0 losses) and over plain RRF is not statistically significant at n = 40.
*   **Plain fusion slightly hurts.** RRF of a strong BM25 and a weaker dense retriever ranks below BM25 alone; the cross-encoder recovers it.
*   **Grounding holds.** Every answer the judge saw was faithful to its sources, and every unanswerable question was refused, including the five in-domain ones with invented model names.
*   **Both false refusals had the evidence ranked first.** The loss is in generation or citation enforcement (one uncited sentence turns an answer into a refusal), not retrieval.

**Limits.**

*   **The question style favours keyword search.** Questions were written from a single chunk and name its specific model or dataset, which is why BM25 alone scores 0.97. Real users paraphrase more; vector search matters more then.
*   **Single-hop only.** There are no multi-hop questions here; the earlier evaluation below found those are the weak spot.
*   **The judge is strict on reference wording.** Of the three 0.5 scores, one answer ("GPT-6 sol") was exactly the source text where the reference was truncated, and two named the right answer plus one extra item.
*   **Small n.** One question is 2.5 points.

### Earlier evaluation (5 documents, v2.1)

> These numbers come from a 5-document corpus. Its scripts, golden set and documents are **not in this repository**, and it was measured before chunking switched to LangChain with real overlap, so it cannot be reproduced from this repo.

The golden set (v2.1) had **40 questions over 5 documents**: two research papers, a privacy policy, an IP-camera manual, and a 30-page excerpt of Amazon's 2025 annual report. The mix is 15 factual, 10 multi-hop, 5 numeric and 10 unanswerable (6 near-miss, where the topic is in the documents but the fact is not, and 4 out-of-domain).

Every answerable question carries evidence quotes that are machine-validated against the indexed chunks, so **retrieval is scored deterministically** (hit@k, MRR). An LLM judge is used only for answer quality, and it is a different model family from the generator.

#### Retrieval (top 5 chunks, 30 answerable questions)

| System | hit@1 | hit@3 | hit@5 | MRR |
| :--- | :---: | :---: | :---: | :---: |
| Vector only | 0.33 | 0.57 | 0.67 | 0.66 |
| BM25 only | 0.43 | 0.73 | 0.80 | 0.78 |
| Hybrid (RRF) | 0.40 | 0.67 | 0.80 | 0.73 |
| **Hybrid + cross-encoder rerank** | 0.43 | 0.77 | **0.87** | 0.77 |

hit@k counts a question only if *all* its evidence passages are in the top k; MRR uses the first relevant chunk.

#### End to end

| Metric | Result |
| :--- | :--- |
| Correct abstention on unanswerable questions | **10/10** (6 near-miss, 4 out-of-domain) |
| False refusals on answerable questions | 1/30 |
| Judge correctness / faithfulness | 0.88 / 0.98 |
| Required-fact string check (numbers, names) | 23/24 |
| Citation rate on answered questions | 100% |

By question type (hybrid + rerank, hit@5): factual 15/15, numeric 5/5, multi-hop 6/10.

#### What it found

*   **Retrieval, not generation, is the bottleneck.** When every evidence passage reached the LLM, mean correctness was 0.98 (n = 26). When it did not, 0.25 (n = 4). All four failures are multi-hop questions that need 2-3 separate passages.
*   **The cross-encoder adds the lift; plain fusion does not.** BM25 alone is a strong baseline here. RRF of BM25 and the weaker dense retriever only ties it at hit@5 and is worse at hit@3. Reranking recovers the gap.
*   **Failure causes seen directly in the chunks:** the recursive chunker splits some facts across chunk boundaries, and pypdf fuses math symbols (`Wq and Wv` is extracted as `towq andwv`), which keyword search cannot match.
*   **It refuses instead of guessing.** The one false refusal had BM25 retrieving all three needed passages while the fused and reranked lists dropped one; the model answered "cannot find" rather than inventing a result.

#### Limits

*   **Small n.** One question is worth 3.3 points. Of the retriever comparisons, only hybrid + rerank vs vector-only (6 wins, 0 losses, exact sign test p = 0.03) is statistically solid. The edges over BM25 (3 wins, 1 loss) and RRF (2 wins, 0 losses) are not.
*   **Noise.** Judge correctness on one question moved by 0.5 between two identical runs; treat differences of about ±0.02 as noise.
*   **Authorship.** The golden set was written for this project, not taken from a public benchmark. Questions, reference answers and evidence quotes were drafted with LLM assistance from the extracted document text, and every evidence quote is validated against the index.
*   **One audited correction.** After the first full run, four labels were corrected (two over-specified reference answers, two evidence labels that were too narrow). The four genuine failures were left unchanged.
*   **Format vs correctness.** "Citation rate" is a format check (each sentence has a `[SOURCE n]` tag), not proof that the cited chunk supports the sentence. Support is measured separately by the judge's faithfulness score.
*   **Superseded v1.** The first evaluation (10 easy questions about a single document, scores near 0.96) has been removed: its source document is no longer available, so it could not be re-run.

---

## 📡 Observability

`src/observability.py` wraps the pipeline and records, per request: latency for each of six steps (BM25, vector search, RRF, rerank, generation, citation validation), prompt and completion tokens, estimated cost, citation rate and top rerank score. Traces go to `data/traces.db`; `src/metrics.py` computes p50/p95 latency, cost totals and citation-rate drift; `src/dashboard.py` charts them.

```bash
python3 -c "from src.observability import traced_ask; print(traced_ask('Your question here')['trace'])"
PYTHONPATH=. python -m src.metrics
PYTHONPATH=. streamlit run src/dashboard.py --server.port 8502
```

Two caveats:

*   **Cold-start inflates latency.** The first request in a fresh Python process includes loading the embedding model and reranker. In one set of traces on a CPU-only laptop with a small corpus, the first request took 13.1 s and the next two took 1.3 s and 1.1 s. The dashboard currently counts the cold request; flagging it separately is on the roadmap.
*   **Cost is an estimate.** It is token counts multiplied by the `PRICING` table in `observability.py`, whose prices are placeholders. Verify them against current Groq pricing before quoting any figure (on the free tier the real cost is zero).

---

## 🧠 Design Decisions

*   **Hybrid retrieval.** Keyword search catches exact terms and numbers; dense search catches paraphrases. In both evaluations BM25 alone was a strong baseline, so the case for hybrid rests on the reranker, and it is reported that way above.
*   **RRF over score blending.** BM25 and cosine scores live on unrelated scales; rank-based fusion avoids normalizing them.
*   **Cross-encoder rerank.** It reads query and chunk together, which is more precise than comparing independent embeddings, but too slow to run over a whole corpus. It reranks about 20 candidates.
*   **Chunking.** On the five-document corpus, fixed-size gave 659 chunks (average 466 chars), recursive 618 (439) and sentence-based 529 (618). Recursive is the default. The choice was made on chunk shape and was not ablated against retrieval metrics.
*   **Local retrieval stack, hosted generator.** Everything except generation runs locally, so indexing costs nothing and works offline. Generation uses Groq for speed.
*   **Custom judge instead of RAGAS.** The RAGAS versions available at the time conflicted with the pinned LangChain stack and failed on import, so the judge was a short custom implementation. Retrieval and abstention are scored without any LLM; the judge only grades answer correctness and faithfulness.

---

## ⚠️ Known Limitations

*   Multi-hop retrieval is the weak spot (6/10 at hit@5 in the earlier 5-document evaluation; the arXiv evaluation has no multi-hop questions yet).
*   Retrieval runs locally on embedded Qdrant, which warns above 20,000 points. The client is opened once per process (~7 s at 196k chunks), so only the first query is slow; past a few hundred thousand chunks, Qdrant server or Cloud is the next step.
*   Only ingestion is serverless; querying (Streamlit, Qdrant, BM25, reranker) runs on the user's machine.
*   The largest image-heavy PDFs take close to the Lambda's 300 s timeout in pypdf.
*   `scripts/fetch_arxiv.py` downloads the newest cs.CL papers, so a later run fetches a different corpus.
*   Text extraction is lossy: pypdf drops some ligatures (`fine-tuned` can become `ne tuned`), splits hyphenated words and fuses math symbols.
*   The generator is a reasoning model sampled at temperature 0.1, so answers vary slightly between runs.
*   Single user and local use only: no authentication or multi-tenancy, and it has been exercised on hundreds of chunks, not millions.

---

## 🔁 CI/CD

`.github/workflows/ci.yml` runs on every push and pull request, with no secrets, AWS account or documents needed:

*   **Unit tests:** chunk overlap, PDF text cleanup, citation enforcement, the Lambda chunk builder and Qdrant client reuse across a rebuild (`pytest tests/`).
*   **Template lint:** `cfn-lint template.yaml`.
*   **Lambda image:** builds the arm64 image and chunks and embeds a file on a read-only disk with no network, the way Lambda runs it.

Deployment is manual (`docs/AWS_DEPLOY.md`). The evaluation is not in CI: it needs the 1.6 GB corpus and a Groq key.

---

## 🗺️ Roadmap

- [x] Hybrid retrieval (BM25 + dense) with RRF
- [x] Cross-encoder reranking
- [x] Citation enforcement and validation
- [x] Per-request tracing and metrics dashboard
- [x] Golden set v2.1 with hit@k / MRR ablation and cross-model judge
- [x] Serverless ingestion on AWS (S3 → container Lambda), run on 1,000 documents
- [x] CI: unit tests, SAM template lint, Lambda image build
- [x] 50-question evaluation over the 1,000-paper corpus
- [x] Cached Qdrant client: warm queries ~1 s at 196k chunks (was ~8 s)
- [ ] Multi-hop questions in the arXiv evaluation
- [ ] Retrieval-quality gate in CI (hit@5 / MRR on a fixed question set)
- [ ] Experiments against the frozen baseline, one variable at a time: larger `top_n`, query decomposition for multi-hop questions, PyMuPDF extraction (faster than pypdf on image-heavy PDFs), a stronger dense retriever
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