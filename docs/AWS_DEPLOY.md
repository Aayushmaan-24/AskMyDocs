# Serverless ingestion on AWS (S3 + Lambda)

Upload a document to `s3://<bucket>/raw/` → S3 triggers the ingestion Lambda → it extracts text page by page, chunks it
with LangChain's `RecursiveCharacterTextSplitter`, embeds the chunks with BGE-small (baked into the image) and writes
`processed/<file>.json`. Locally, `python -m src.s3_sync` pulls every processed file and builds the Qdrant + BM25
indexes without re-embedding, and the Streamlit app answers from them with page-level citations.

```
data/corpus/*.pdf ──aws s3 sync──▶ S3 raw/ ──event──▶ Lambda (container, arm64) ──▶ S3 processed/*.json
                                                                                        │
                                              streamlit run app.py ◀── src.s3_sync ◀────┘
```

| File | What it is |
| :--- | :--- |
| `template.yaml` | SAM stack: the S3 bucket and the Lambda with its `raw/` trigger |
| `ingest_lambda/Dockerfile` | Lambda image (Python 3.12, arm64, embedding model baked in, ~1.3 GB) |
| `ingest_lambda/handler.py` | Lambda entry point; reuses `src/ingestion.py` and `src/indexing.py` |
| `src/s3_sync.py` | Pulls `processed/` and rebuilds the local indexes |
| `scripts/fetch_arxiv.py` | Downloads N arXiv PDFs for a 1,000+ document corpus |

---

## Step 0 — Downloads (one time)

1. **AWS account on the Free plan ($0)**: sign up at <https://aws.amazon.com/free/> and choose the **Free plan**
   (not Paid). A Free-plan account cannot be charged: usage is paid from sign-up credits (up to $200), and this
   project uses a few cents of them. The plan lasts 6 months or until the credits run out; then AWS closes the
   account unless you upgrade, so finish and measure within that window (see *Costs* below). Do **not** click
   "Upgrade to Paid plan" if AWS prompts you.
2. **AWS CLI v2** (official macOS installer):
   ```bash
   curl -o /tmp/AWSCLIV2.pkg https://awscli.amazonaws.com/AWSCLIV2.pkg
   sudo installer -pkg /tmp/AWSCLIV2.pkg -target /
   aws --version
   ```
3. **AWS SAM CLI** (official installer for Apple Silicon; use `aws-sam-cli-macos-x86_64.pkg` on Intel Macs):
   ```bash
   curl -L -o /tmp/sam.pkg https://github.com/aws/aws-sam-cli/releases/latest/download/aws-sam-cli-macos-arm64.pkg
   sudo installer -pkg /tmp/sam.pkg -target /
   sam --version
   ```
4. **Docker**: already installed here (OrbStack). It must be running for `sam build`.
5. **Python deps**: `source .venv/bin/activate && pip install -r requirements.txt` (adds `boto3`).

## Step 1 — Credentials

In the AWS console: *IAM → Users → Create user* (e.g. `askmydocs-deployer`) → *Attach policies directly* →
`AdministratorAccess` (simplest for a personal account; tighten later) → open the user → *Security credentials →
Create access key → Command Line Interface*. Copy the key ID and secret, then:

```bash
aws configure
# AWS Access Key ID:     <key id>
# AWS Secret Access Key: <secret>
# Default region name:   ap-south-1        (Mumbai; any region with Lambda arm64 works)
# Default output format: json
aws sts get-caller-identity               # should print your account id
```

Never commit these keys; `aws configure` stores them in `~/.aws/`, outside the repo.

## Step 2 — Test locally first

```bash
source .venv/bin/activate
PYTHONPATH=. pytest tests/test_ingestion_lambda.py -q        # chunker overlap, citation enforcement, Lambda chunking

# the real Lambda image, on a read-only disk with no network, as Lambda runs it
docker build --platform linux/arm64 -f ingest_lambda/Dockerfile -t askmydocs-ingest:test .
docker run --rm --read-only --tmpfs /tmp --network none -e AWS_DEFAULT_REGION=us-east-1 \
  --entrypoint python askmydocs-ingest:test -c "
import pathlib; from handler import build_chunks
p = pathlib.Path('/tmp/t.txt'); p.write_text('test sentence. ' * 100)
print(len(build_chunks(str(p))), 'chunks')"
```

## Step 3 — Deploy

```bash
# OrbStack users: SAM looks for /var/run/docker.sock, so point it at OrbStack's socket first
export DOCKER_HOST=unix://$HOME/.orbstack/run/docker.sock

sam build
sam deploy --guided
#   Stack Name: askmydocs
#   AWS Region: ap-south-1
#   Confirm changes before deploy: y
#   Allow SAM CLI IAM role creation: y
#   Disable rollback: n
#   Create managed ECR repositories for all functions? y
#   Save arguments to configuration file: y      (later deploys are just `sam build && sam deploy`)
```

The outputs print `BucketName` (e.g. `askmydocs-123456789012-ap-south-1`) and `FunctionName`. Save them:

```bash
export ASKMYDOCS_BUCKET=$(aws cloudformation describe-stacks --stack-name askmydocs \
  --query "Stacks[0].Outputs[?OutputKey=='BucketName'].OutputValue" --output text)
export ASKMYDOCS_FN=$(aws cloudformation describe-stacks --stack-name askmydocs \
  --query "Stacks[0].Outputs[?OutputKey=='FunctionName'].OutputValue" --output text)
echo $ASKMYDOCS_BUCKET $ASKMYDOCS_FN
```

## Step 4 — Smoke test with one document

```bash
aws s3 cp data/pdfs/<some-file>.pdf s3://$ASKMYDOCS_BUCKET/raw/
sleep 60
aws s3 ls s3://$ASKMYDOCS_BUCKET/processed/
sam logs -n IngestFunction --stack-name askmydocs --tail     # Ctrl-C to stop
```

The first invocation is a cold start (pulling a 1.3 GB image) and can take 30–60 s; later ones are fast.

## Step 5 — Build and ingest a 1,000+ document corpus

```bash
python scripts/fetch_arxiv.py --n 1000 --category cs.CL --out data/corpus   # ~1-2 GB, ~1-2 h (arXiv asks for 3 s between requests); resumable
ls data/corpus | wc -l

aws s3 sync data/corpus s3://$ASKMYDOCS_BUCKET/raw/
```

Each upload triggers one Lambda invocation; AWS runs them in parallel up to your account's concurrency limit and
retries throttled ones automatically. Watch progress until both counts match:

```bash
aws s3 ls s3://$ASKMYDOCS_BUCKET/raw/ --recursive | wc -l
aws s3 ls s3://$ASKMYDOCS_BUCKET/processed/ --recursive | wc -l
```

If `processed` stalls below `raw`, find the failures:

```bash
aws logs filter-log-events --log-group-name /aws/lambda/$ASKMYDOCS_FN --filter-pattern "ERROR" \
  --query "events[].message" --output text | head -50
```

Re-trigger one failed file by uploading it again (`aws s3 cp data/corpus/<id>.pdf s3://$ASKMYDOCS_BUCKET/raw/`).

## Step 6 — Pull the corpus and query it

```bash
PYTHONPATH=. python -m src.s3_sync       # prints "<N> documents → <M> chunks"; builds Qdrant + BM25 locally
PYTHONPATH=. streamlit run app.py
```

Every answer cites `[SOURCE n]`, which the UI maps to file and page. Any answer with a sentence lacking a citation is
replaced by "I cannot find this in the provided documents." (`enforce_citations` in `src/pipeline.py`).

## Step 7 — Measure before you claim it

Record the real numbers from your run; they are what make the project description true:

```bash
aws s3 ls s3://$ASKMYDOCS_BUCKET/processed/ --recursive | wc -l     # documents ingested by Lambda
PYTHONPATH=. python -c "import json; print(len(json.load(open('data/chunks/chunks.json'))), 'chunks')"
```

## Costs: $0 out of pocket

Every piece is either free or tiny enough to come out of Free-plan credits:

| Service | What this project uses | Cost |
| :--- | :--- | :--- |
| Lambda | ~1,000 invocations, roughly 60k GB-seconds at 2 GB | Always-free tier (1M requests, 400k GB-s per month) |
| S3 | ~1–2 GB of PDFs + chunk JSON | A few cents/month, paid from credits |
| ECR | the ~1.3 GB Lambda image | ~$0.13/month, paid from credits |
| CloudWatch Logs | Lambda logs | Always-free tier (5 GB) |
| Groq (generation) | the chat answers | Groq's free API tier |
| Qdrant, BM25, embeddings, reranker | everything at query time | Run locally, free |
| arXiv | the corpus | Free, open access |

Check *Billing → Free Tier* in the console after the big run to see credits used. When you have your numbers (and
screenshots of the Lambda, S3 and CloudWatch pages for your portfolio), delete everything so nothing keeps drawing
credits:

```bash
aws s3 rm s3://$ASKMYDOCS_BUCKET --recursive    # a bucket must be empty before the stack can delete it
sam delete --stack-name askmydocs --no-prompts  # Lambda, role, bucket, and the ECR companion stack + images
aws logs delete-log-group --log-group-name /aws/lambda/$ASKMYDOCS_FN   # Lambda creates this itself; sam delete misses it

# SAM's helper bucket (from --resolve-s3) is versioned and survives its stack: empty all versions, then delete both
SB=$(aws s3api list-buckets --query "Buckets[?starts_with(Name,'aws-sam-cli-managed-default')].Name" --output text)
aws s3api delete-objects --bucket $SB --delete "$(aws s3api list-object-versions --bucket $SB \
  --query '{Objects: [Versions,DeleteMarkers][][].{Key:Key,VersionId:VersionId}}' --output json)"
aws s3api delete-bucket --bucket $SB
aws cloudformation delete-stack --stack-name aws-sam-cli-managed-default
```

Finally delete the deployer's access key (IAM → Users → the user → Security credentials) and the user itself.

## Known limits

* Local Qdrant (embedded mode) gets slow past ~20k vectors; 1,000 papers is roughly 100k chunks. If queries feel slow,
  move the index to Qdrant Cloud's free tier and point `QdrantClient(url=..., api_key=...)` at it in `src/indexing.py`.
* Deleting a file from `raw/` does not delete its `processed/` JSON; remove both, then re-run `src.s3_sync`.
* Scanned PDFs with no text layer produce zero chunks (they are counted as processed but contribute nothing).
* Image-heavy PDFs can take ~300 s in pypdf, right at the function's timeout. Don't raise the timeout much further:
  with no retries, 1,000 docs × 300 s × 2 GB = 600k GB-s is already past the 400k always-free allowance if *every* doc hung.
* New accounts often have a Lambda concurrency limit of 10, so 1,000 documents take ~50–70 minutes; throttled
  uploads wait in Lambda's async queue (up to 6 hours) rather than failing.
