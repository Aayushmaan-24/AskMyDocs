"""
indexing.py — Build Qdrant vector index + BM25 index from chunks
"""

import json
import pickle
from pathlib import Path
import bm25s
import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import(
    Distance,
    PointStruct,
    VectorParams
)
from rich.console import Console
from rich.progress import track

console = Console()

COLLECTION_NAME = "AskMyDocs"
EMBED_MODEL     = "BAAI/bge-small-en-v1.5"  # 384-dim, ~130MB, fully local
QDRANT_PATH     = "data/qdrant"
BM25_PATH       = "data/chunks/bm25_index.pkl"

# ── 1. Embedder (singleton) ────────────────────────────────────────

_embedder = None

def get_embedder() -> TextEmbedding:
    global _embedder
    if _embedder is None:
        console.print("[cyan]Loading embedding model (first run downloads ~ 130MB)...[/cyan]")
        _embedder = TextEmbedding(EMBED_MODEL)
    return _embedder

def embed_texts(texts: list[str]) -> list[list[float]]:
    embedder = get_embedder()
    vectors = list(embedder.embed(texts, batch_size=32))  # 256 (default) OOMs a 2 GB Lambda on long papers
    return [v.tolist() for v in vectors]

# ── 2. Qdrant vector index ─────────────────────────────────────────

def build_vector_index(chunks: list[dict]) -> QdrantClient:
    Path(QDRANT_PATH).mkdir(parents=True, exist_ok=True)
    client = load_vector_client()  # shared client: local Qdrant locks its folder to one client
    
    # Drop + recreate for clean rebuild
    
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
        console.print("[yellow]Dropped existing Qdrant collection[/yellow]")
        
    client.create_collection(
        collection_name = COLLECTION_NAME,
        vectors_config=VectorParams(size = 384, distance=Distance.COSINE),
    )
    
    if not chunks:
        console.print("[yellow]No chunks to index into Qdrant.[/yellow]")
        return client

    # chunks synced from S3 already carry the Lambda's embeddings; local ones get embedded here
    if all("embedding" in c for c in chunks):
        vectors = [c["embedding"] for c in chunks]
    else:
        console.print(f"[cyan]Embedding {len(chunks)} chunks...[/cyan]")
        vectors = embed_texts([c["text"] for c in chunks])

    batch = 1000  # bounded memory for large (1,000+ document) corpora
    for start in track(range(0, len(chunks), batch), description="Indexing into Qdrant..."):
        client.upsert(collection_name=COLLECTION_NAME, points=[
            PointStruct(
                id=i,
                vector=[float(x) for x in vectors[i]],
                payload={k: chunks[i][k] for k in ("text", "source", "page", "chunk_id")},
            )
            for i in range(start, min(start + batch, len(chunks)))
        ])

    console.print(f"[green]✓ Qdrant: {len(chunks)} vectors indexed[/green]")
    return client

# ── 3. BM25 index ─────────────────────────────────────────────────

def build_bm25_index(chunks: list[dict]) -> bm25s.BM25:
    if not chunks:
        console.print("[yellow]No chunks to index for BM25.[/yellow]")
        # Create a dummy index or handle absence
        bm25_index = bm25s.BM25()
        Path(BM25_PATH).parent.mkdir(parents=True, exist_ok=True)
        with open(BM25_PATH, "wb") as f:
            pickle.dump({"index":bm25_index, "corpus": []}, f)
        return bm25_index

    texts = [c['text'] for c in chunks]
    
    # tokenize
    tokenized = bm25s.tokenize(texts, stopwords="en")
    
    # build index
    bm25_index = bm25s.BM25()
    bm25_index.index(tokenized)
    
    # save index and corpus
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"index":bm25_index, "corpus": chunks}, f)
    
    console.print(f"[green]✓ BM25: {len(texts)} documents indexed → {BM25_PATH}[/green]")
    return bm25_index

# ── 4. Load helpers (used by retrieval.py) ────────────────────────

_vector_client = None

def load_vector_client() -> QdrantClient:
    # opening local Qdrant at ~196k points takes ~7 s, so open it once per process
    global _vector_client
    if _vector_client is None:
        _vector_client = QdrantClient(path=QDRANT_PATH)
    return _vector_client

def load_bm25() -> tuple[bm25s.BM25, list[dict]]:
    with open(BM25_PATH, 'rb') as f:
        data = pickle.load(f)
    return data['index'], data['corpus']

# ── 5. Main ───────────────────────────────────────────────────────

if __name__ == '__main__':
    from src.ingestion import load_chunks
    
    chunks = load_chunks()
    console.print(f"\n[bold]Building indexes for {len(chunks)} chunks...[/bold]\n")
    
    build_vector_index(chunks)
    build_bm25_index(chunks)
    
    console.print("\n[bold green]Both indexes built successfully.[/bold green]")
