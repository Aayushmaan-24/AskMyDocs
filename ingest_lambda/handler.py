"""
handler.py — AWS Lambda: S3 upload to raw/ → parse, chunk, embed → processed/<name>.json
Reuses src/ingestion.py and src/indexing.py so local and cloud chunks are identical.
"""

import json
import urllib.parse
from pathlib import Path

import boto3

from src.indexing import embed_texts
from src.ingestion import chunk_recursive, deduplicate, load_document

s3 = boto3.client("s3")


def build_chunks(path: str) -> list[dict] | None:
    """Chunks with embeddings for one file; None if the file type is unsupported."""
    pages = load_document(path)
    if pages is None:
        return None
    chunks = deduplicate(chunk_recursive(pages))
    for chunk, vector in zip(chunks, embed_texts([c["text"] for c in chunks]) if chunks else []):
        chunk["embedding"] = vector
    return chunks


def handler(event, context):
    results = []
    for record in event["Records"]:
        bucket = record["s3"]["bucket"]["name"]
        key = urllib.parse.unquote_plus(record["s3"]["object"]["key"])
        local = Path("/tmp") / Path(key).name  # basename keeps citations as "file.pdf, page n"
        s3.download_file(bucket, key, str(local))
        try:
            chunks = build_chunks(str(local))
        finally:
            local.unlink(missing_ok=True)
        if chunks is None:
            print(f"skipped unsupported file: {key}")
            continue
        # an empty list (e.g. a scanned PDF with no text layer) is still written, so it counts as processed
        out_key = "processed/" + key.removeprefix("raw/") + ".json"
        s3.put_object(Bucket=bucket, Key=out_key, Body=json.dumps(chunks), ContentType="application/json")
        results.append({"key": key, "chunks": len(chunks)})
    print(json.dumps(results))
    return results
