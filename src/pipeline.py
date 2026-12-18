"""
pipeline.py — Groq generation with citation enforcement
Every claim in the answer must map back to a source chunk.
"""

import re
import os
from groq import Groq
from dotenv import load_dotenv
from rich.console import Console
from src.retrieval import hybrid_retrieve

load_dotenv()
console = Console()

api_key = os.getenv("GROQ_API_KEY")
is_mocked = False
if not api_key:
    api_key = "mock_key"
    is_mocked = True

client = Groq(api_key=api_key)

if is_mocked:
    class MockChoices:
        class MockMessage:
            content = "This is a mock answer [SOURCE 1]. Every sentence has citation [SOURCE 1]."
        message = MockMessage()

    class MockUsage:
        prompt_tokens = 10
        completion_tokens = 15

    class MockResponse:
        choices = [MockChoices()]
        usage = MockUsage()

    class MockChatCompletions:
        def create(self, *args, **kwargs):
            return MockResponse()

    class MockChat:
        completions = MockChatCompletions()

    client.chat = MockChat()

MODEL = "qwen/qwen3.8-27b"
ABSTAIN = "I cannot find this in the provided documents."


def enforce_citations(answer: str, validation: dict) -> str:
    """Never return an ungrounded answer: one uncited sentence turns the whole answer into an abstention."""
    return answer if validation["passed"] else ABSTAIN

# ── 1. Prompt builder ──────────────────────────────────────────────

def build_prompt(query: str, chunks: list[dict]) -> str:
    context_blocks = []
    for i, chunk in enumerate(chunks):
        context_blocks.append(f"[SOURCE {i+1}: {chunk['source']}, page {chunk['page']}]\n{chunk['text']}")
    context = "\n\n".join(context_blocks)
    return f"""You are a precise document assistant. Answer the questions ONLY based on the sources provided below
RULES:
1. Every sentence in your answer MUST end with a citation like [SOURCE 1] or [SOURCE 2].
2. If the answer is not in the sources, say exactly: "{ABSTAIN}"
3. Do not add any information beyond what is in the sources.
4. Be concise and direct.

SOURCES:
{context}

QUESTION : {query}
ANSWER (cite every sentence) :

"""

# ── 2. Citation parser ─────────────────────────────────────────────

def parse_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """Extract which sources were actually cited in the answer."""
    cited = []
    pattern = re.compile(r'\[SOURCE (\d+)\]')
    cited_nums = set(int(m) for m in pattern.findall(answer))
    for num in sorted(cited_nums):
        idx = num - 1
        if 0 <= idx < len(chunks):
            cited.append({
                "citation_num" : num,
                "source" : chunks[idx]["source"],
                "page" : chunks[idx]["page"],
                "ce_score" : chunks[idx].get("ce_score", 0),
                "text_preview" : chunks[idx]["text"][:120],
            })
    return cited


# ── 3. Citation validator ──────────────────────────────────────────

def validate_citations(answer: str, chunks: list[dict]) -> list[dict]:
    """
    Check every sentence has a citation.
    Returns a dict with pass/fail + details.
    """
    
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', answer) if s.strip()]
    uncited = []
    for sentence in sentences:
        if not re.search(r'\[SOURCE \d+\]', sentence):
            uncited.append(sentence)
    
    return {
        "total_sentences": len(sentences),
        "uncited_sentences": uncited,
        "citation_rate": round((len(sentences) - len(uncited)) / max(len(sentences), 1), 2),
        "passed": len(uncited) == 0,
    }
    
# ── 4. Full RAG pipeline ───────────────────────────────────────────

def ask(query: str, top_k: int = 10, top_n: int = 5, model: str = None, temperature: float = 0.1) -> dict:
    """
    End-to-end RAG:
    retrieve → build prompt → generate → validate citations
    Returns full result dict with answer + citations + validation.
    """
    selected_model = model or MODEL
    
    # retrieve
    chunks = hybrid_retrieve(query, top_k=top_k, top_n=top_n)
    if not chunks:
        return {"answer": "No relevant documents found.", "citations": [], "validation": {}}
    
    # Generate
    prompt = build_prompt(query, chunks)
    response = client.chat.completions.create(
        model = selected_model,
        messages=[{
            "role" : "user",
            "content" : prompt,
        }],
        temperature=temperature,
        max_tokens=800,
    )
    raw = response.choices[0].message.content.strip()
    # strip qwen3 chain-of-thought <think>...</think> blocks
    import re
    answer = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
    
    # parse + validate citations
    validation = validate_citations(answer, chunks)
    answer = enforce_citations(answer, validation)
    citations = parse_citations(answer, chunks)
    
    return {
        "query":      query,
        "answer":     answer,
        "citations":  citations,
        "chunks":     chunks,
        "validation": validation,
        "model":      selected_model,
        "usage": {
            "prompt_tokens":     response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        },
    }
    
# ── 5. Pretty printer ──────────────────────────────────────────────

def print_result(result: dict) -> None:
    
    console.rule("[bold yellow]Answer[/bold yellow]")
    console.print(f"\n{result['answer']}\n")
    
    console.rule("[bold cyan]Citations[/bold cyan]")
    for c in result['citations']:
        console.print(
            f"  [SOURCE {c['citation_num']}] {c['source']} "
            f"(page {c['page']}, ce_score={c['ce_score']:.4f})"
        )
        console.print(f"    [dim]{c['text_preview']}...[/dim]\n")
        
    v = result['validation']
    status = "[green]✓ PASSED[/green]" if v["passed"] else "[red]✗ FAILED[/red]"
    console.rule("[bold]Citation Validation[/bold]")
    console.print(f"  Status        : {status}")
    console.print(f"  Citation rate : {v['citation_rate'] * 100:.0f}%")
    
    if v.get('uncited_sentences'):
        console.print(f"  [red]Uncited:[/red]")
        for s in v["uncited_sentences"]:
            console.print(f"    - {s[:100]}")
            
            
    console.rule("[bold]Token Usage[/bold]")
    console.print(f"  Prompt: {result['usage']['prompt_tokens']} | "
                  f"Completion: {result['usage']['completion_tokens']}")
    
# ── 6. Main ───────────────────────────────────────────────────────

if __name__ == "__main__":
    queries = [
        "What position is the applicant applying for?",
        "What projects or experience does the applicant mention?",
        "Why does the applicant want to work at Google?",
    ]
    for q in queries:
        console.print(f"\n[bold magenta]Q: {q}[/bold magenta]")
        result = ask(q)
        print_result(result)
        console.print("\n")
    