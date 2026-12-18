"""
s3_sync.py — Pull the chunks the ingestion Lambda wrote to S3 and rebuild the local indexes.
Usage: ASKMYDOCS_BUCKET=<bucket> python -m src.s3_sync
"""

import json
import os

import boto3
import numpy as np
from rich.console import Console

from src.indexing import build_bm25_index, build_vector_index
from src.ingestion import deduplicate, save_chunks

console = Console()


def sync(bucket: str) -> list[dict]:
    s3 = boto3.client("s3")
    chunks, files = [], 0
    # shortcut: one GET per document, sequential; fine for a few thousand docs, parallelise beyond that
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="processed/"):
        for obj in page.get("Contents", []):
            for chunk in json.loads(s3.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()):
                chunk["embedding"] = np.asarray(chunk["embedding"], dtype=np.float32)  # ~8x less RAM than a list
                chunks.append(chunk)
            files += 1
    chunks = deduplicate(chunks)
    console.print(f"[bold]{files} documents → {len(chunks)} chunks from s3://{bucket}/processed/[/bold]")

    build_vector_index(chunks)  # uses the Lambda's embeddings, no re-embedding
    for chunk in chunks:
        del chunk["embedding"]
    save_chunks(chunks)
    build_bm25_index(chunks)
    return chunks


if __name__ == "__main__":
    sync(os.environ["ASKMYDOCS_BUCKET"])
