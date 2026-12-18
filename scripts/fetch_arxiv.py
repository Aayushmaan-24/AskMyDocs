"""
fetch_arxiv.py — Download N open-access arXiv PDFs to build a 1,000+ document corpus.
Usage: python scripts/fetch_arxiv.py --n 1000 --category cs.CL --out data/corpus
Respects arXiv's API terms: one request every 3 seconds.
"""

import argparse
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

ATOM = "{http://www.w3.org/2005/Atom}"
HEADERS = {"User-Agent": "askmydocs-corpus-fetcher"}

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=1000)
parser.add_argument("--category", default="cs.CL")
parser.add_argument("--out", default="data/corpus")
args = parser.parse_args()

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
saved = len(list(out.glob("*.pdf")))  # resumable: already-downloaded files are skipped
start = 0
while saved < args.n:
    try:
        feed = requests.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"cat:{args.category}", "start": start, "max_results": 100,
                    "sortBy": "submittedDate"},
            headers=HEADERS, timeout=60,
        )
        feed.raise_for_status()
    except requests.RequestException as e:  # network blips: wait and retry the same page
        print(f"feed error ({e}); retrying in 30 s")
        time.sleep(30)
        continue
    entries = ET.fromstring(feed.content).findall(f"{ATOM}entry")
    if not entries:
        break
    start += len(entries)
    for entry in entries:
        if saved >= args.n:
            break
        arxiv_id = entry.find(f"{ATOM}id").text.rsplit("/", 1)[-1]
        target = out / f"{arxiv_id.replace('/', '_')}.pdf"
        if target.exists():
            continue
        time.sleep(3)
        try:
            pdf = requests.get(f"https://arxiv.org/pdf/{arxiv_id}", headers=HEADERS, timeout=120)
        except requests.RequestException as e:  # skip this paper; a re-run picks it up
            print(f"skipped {arxiv_id}: {e}")
            continue
        if pdf.ok and pdf.content.startswith(b"%PDF"):
            target.write_bytes(pdf.content)
            saved += 1
            print(f"[{saved}/{args.n}] {target.name}", flush=True)
    time.sleep(3)

print(f"done: {saved} PDFs in {out}")
