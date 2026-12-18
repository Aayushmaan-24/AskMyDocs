"""
arxiv_eval.py: 50-question evaluation over the 1,000-paper arXiv corpus.

  PYTHONPATH=. python -m eval.arxiv_eval build   # write eval/golden_arxiv.json + eval/corpus_ids.txt
  PYTHONPATH=. python -m eval.arxiv_eval run     # write eval/results_arxiv.json (resumes if interrupted)

Retrieval is scored without an LLM: a hit is the source chunk, or any chunk containing the
verbatim evidence quote. Questions and judging use openai/gpt-oss-120b, a different family
from the generator (qwen). Fits Groq's free tier (100 requests/day per model).
"""

import json
import random
import re
import sys
import time
from pathlib import Path

import groq

from src.ingestion import load_chunks
from src.pipeline import ABSTAIN, ask, client
from src.retrieval import reciprocal_rank_fusion, rerank, retrieve_bm25, retrieve_vector

HERE = Path(__file__).parent
GOLDEN = HERE / "golden_arxiv.json"
RESULTS = HERE / "results_arxiv.json"
JUDGE = "openai/gpt-oss-120b"
N_ANSWERABLE = 40
VARIANTS = ["bm25", "vector", "hybrid_rrf", "hybrid_rerank"]

OUT_OF_DOMAIN = [
    "What is the boiling point of tungsten in degrees Celsius?",
    "Who won the 2018 FIFA World Cup final?",
    "How many moons does Neptune have?",
    "Who painted the ceiling of the Sistine Chapel?",
    "What is the capital of Burkina Faso?",
]
# in-domain but about models/benchmarks that do not exist; build() checks no chunk mentions them
NEAR_MISS = [
    ("What learning rate was used to fine-tune ZephyrQuill-9B?", "zephyrquill"),
    ("How many languages does the LexiCrane benchmark cover?", "lexicrane"),
    ("What context length does the Marbleformer architecture support?", "marbleformer"),
    ("Which tokenizer does TokenTundra-7B use?", "tokentundra"),
    ("What accuracy did PolyHarbor reach on GSM8K?", "polyharbor"),
]

GEN_PROMPT = """You are writing a retrieval test set over 1,000 arXiv NLP papers.
For each passage, write ONE question that:
- is answerable from that passage alone;
- names the specific method, model, dataset or benchmark, so it points to this paper among 1,000 NLP papers (never "the proposed method", "the authors" or "the passage");
- is never about a paper title, an author list or a figure caption;
- paraphrases: no more than 3 consecutive words copied from the passage, except names;
- has a short reference answer.
Also give "evidence": an exact, verbatim substring of the passage (10-40 words) that contains the answer.
If a passage has no specific, self-contained fact (references, bare numbers, boilerplate), set "skip": true.
Return JSON: {"items": [{"id": <passage id>, "skip": false, "question": "...", "answer": "...", "evidence": "..."}]}

"""

JUDGE_PROMPT = """Grade a RAG system's answer.
Question: {q}
Reference answer: {ref}
System answer: {ans}
Sources the system was given:
{sources}

Return JSON {{"correctness": 0 | 0.5 | 1, "faithful": 0 | 1}}.
correctness: 1 = matches the reference, 0.5 = partly right or incomplete, 0 = wrong.
faithful: 1 if every claim in the system answer is supported by the sources, else 0."""


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def chat_json(model: str, prompt: str) -> dict:
    """One JSON call, waiting out free-tier rate limits instead of failing."""
    for attempt in range(6):
        try:
            r = client.chat.completions.create(
                model=model, messages=[{"role": "user", "content": prompt}], temperature=0,
                response_format={"type": "json_object"}, reasoning_effort="low", max_tokens=3000)
            return json.loads(r.choices[0].message.content)
        except groq.RateLimitError:
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("rate limited 6 times; rerun later, progress is saved")


def usable(text: str) -> bool:
    # skip reference lists, tables and fragments: they make vague questions
    return (len(text) >= 400 and text.count("et al") <= 1 and "@" not in text
            and not re.search(r"Proceedings|arXiv preprint|^Figure \d", text)
            and len(re.findall(r"\b(19|20)\d\d\b", text)) <= 2
            and sum(ch.isalpha() for ch in text) / len(text) > 0.7)


def build() -> None:
    chunks = load_chunks()
    (HERE / "corpus_ids.txt").write_text(
        "\n".join(sorted({c["source"].removesuffix(".pdf") for c in chunks})) + "\n")

    corpus_text = " ".join(norm(c["text"]) for c in chunks)
    for _, name in NEAR_MISS:
        assert name not in corpus_text, f"near-miss name {name} is in the corpus"

    by_paper: dict[str, list[dict]] = {}
    for c in chunks:
        if usable(c["text"]):
            by_paper.setdefault(c["source"], []).append(c)
    rng = random.Random(42)
    papers = sorted(by_paper)
    rng.shuffle(papers)
    picks = [rng.choice(by_paper[p]) for p in papers]

    items: list[dict] = []
    for start in range(0, len(picks), 5):
        if len(items) >= N_ANSWERABLE:
            break
        batch = picks[start:start + 5]
        prompt = GEN_PROMPT + "\n\n".join(f"[PASSAGE {i}]\n{c['text']}" for i, c in enumerate(batch))
        for it in chat_json(JUDGE, prompt).get("items", []):
            i = it.get("id")
            if it.get("skip") or not isinstance(i, int) or not 0 <= i < len(batch):
                continue
            c = batch[i]
            if not it.get("evidence") or norm(it["evidence"]) not in norm(c["text"]):
                continue  # evidence must be verbatim, or the retrieval score is meaningless
            items.append({"question": it["question"], "answer": it["answer"], "evidence": it["evidence"],
                          "source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"]})
        print(f"{len(items)} questions after {start + 5} passages")
        time.sleep(10)

    golden = [{"id": f"a{i:02d}", "type": "answerable", **q} for i, q in enumerate(items[:N_ANSWERABLE])]
    golden += [{"id": f"o{i}", "type": "out_of_domain", "question": q} for i, q in enumerate(OUT_OF_DOMAIN)]
    golden += [{"id": f"n{i}", "type": "near_miss", "question": q} for i, (q, _) in enumerate(NEAR_MISS)]
    GOLDEN.write_text(json.dumps(golden, indent=2) + "\n")
    print(f"wrote {len(golden)} questions to {GOLDEN}")


def first_hit(results: list[dict], q: dict, k: int = 5) -> int | None:
    """1-based rank of the first relevant chunk in the top k, or None."""
    ev = norm(q["evidence"])
    for rank, r in enumerate(results[:k], 1):
        if r["chunk_id"] == q["chunk_id"] or ev in norm(r["text"]):
            return rank
    return None


def run() -> None:
    golden = json.loads(GOLDEN.read_text())
    done = {r["id"]: r for r in json.loads(RESULTS.read_text())} if RESULTS.exists() else {}
    for q in golden:
        if q["id"] in done:
            continue
        row = {"id": q["id"], "type": q["type"]}
        if q["type"] == "answerable":
            bm25 = retrieve_bm25(q["question"], top_k=10)
            vec = retrieve_vector(q["question"], top_k=10)
            fused = reciprocal_rank_fusion(bm25, vec)
            ranked = {"bm25": bm25, "vector": vec, "hybrid_rrf": fused,
                      "hybrid_rerank": rerank(q["question"], [dict(f) for f in fused], top_n=5)}
            row["rank"] = {v: first_hit(ranked[v], q) for v in VARIANTS}

        for attempt in range(6):
            try:
                res = ask(q["question"])
                break
            except groq.RateLimitError:
                time.sleep(30 * (attempt + 1))
        else:
            raise RuntimeError("rate limited 6 times; rerun later, progress is saved")
        row["answered"] = not res["answer"].startswith((ABSTAIN, "No relevant documents"))
        row["answer"] = res["answer"]

        if q["type"] == "answerable" and row["answered"]:
            sources = "\n\n".join(f"[SOURCE {i + 1}] {c['text']}" for i, c in enumerate(res["chunks"]))
            row["judge"] = chat_json(JUDGE, JUDGE_PROMPT.format(
                q=q["question"], ref=q["answer"], ans=res["answer"], sources=sources))

        done[q["id"]] = row
        RESULTS.write_text(json.dumps(list(done.values()), indent=2) + "\n")
        print(q["id"], row.get("rank"), "answered" if row["answered"] else "abstained", row.get("judge", ""))
        time.sleep(8)  # stay under 8,000 tokens/minute
    report(list(done.values()))


def report(rows: list[dict]) -> None:
    ans = [r for r in rows if r["type"] == "answerable"]
    print(f"\nRetrieval over {len(ans)} answerable questions (top 5):")
    print(f"{'variant':<15} hit@1  hit@3  hit@5  MRR")
    for v in VARIANTS:
        ranks = [r["rank"][v] for r in ans]
        hit = lambda k: sum(1 for x in ranks if x and x <= k) / len(ranks)
        mrr = sum(1 / x for x in ranks if x) / len(ranks)
        print(f"{v:<15} {hit(1):.2f}   {hit(3):.2f}   {hit(5):.2f}   {mrr:.2f}")

    for t in ("out_of_domain", "near_miss"):
        un = [r for r in rows if r["type"] == t]
        print(f"Correct abstention, {t}: {sum(not r['answered'] for r in un)}/{len(un)}")
    print(f"False refusals on answerable: {sum(not r['answered'] for r in ans)}/{len(ans)}")
    judged = [r["judge"] for r in ans if "judge" in r]
    if judged:
        corr = sum(float(j.get("correctness", 0)) for j in judged) / len(judged)
        faith = sum(float(j.get("faithful", 0)) for j in judged) / len(judged)
        print(f"Judge on {len(judged)} answered: correctness {corr:.2f}, faithfulness {faith:.2f}")
    hit_rerank = [r for r in ans if r["rank"]["hybrid_rerank"] and "judge" in r]
    miss_rerank = [r for r in ans if not r["rank"]["hybrid_rerank"] and "judge" in r]
    for label, group in (("evidence retrieved", hit_rerank), ("evidence missed", miss_rerank)):
        if group:
            c = sum(float(r["judge"].get("correctness", 0)) for r in group) / len(group)
            print(f"  correctness when {label}: {c:.2f} (n = {len(group)})")


if __name__ == "__main__":
    {"build": build, "run": run, "report": lambda: report(json.loads(RESULTS.read_text()))}[sys.argv[1]]()
