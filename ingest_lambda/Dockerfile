FROM public.ecr.aws/lambda/python:3.12

COPY ingest_lambda/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the embedding model into the image: no download on cold start, works on Lambda's read-only disk
ENV FASTEMBED_CACHE_PATH=/opt/fastembed_cache
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"
ENV HF_HUB_OFFLINE=1

COPY src/__init__.py src/ingestion.py src/indexing.py ${LAMBDA_TASK_ROOT}/src/
COPY ingest_lambda/handler.py ${LAMBDA_TASK_ROOT}/

CMD ["handler.handler"]
