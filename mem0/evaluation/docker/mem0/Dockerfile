FROM python:3.12-slim

WORKDIR /app

# System deps for spaCy native extensions
RUN apt-get update && \
    apt-get install -y --no-install-recommends build-essential git && \
    rm -rf /var/lib/apt/lists/*

# NOTE: the build context is the mem0 repo root (see docker-compose.yml), not
# this directory. requirements.txt no longer pins mem0ai to the upstream
# feat/v3-pipeline branch -- that branch was deleted, so the pinned install
# fails. The library is installed from this checkout instead, which also
# guarantees the server runs the same code the benchmark was aligned against.
COPY evaluation/docker/mem0/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md LICENSE /src/
COPY mem0 /src/mem0
RUN pip install --no-cache-dir /src && rm -rf /src

# Download spaCy English model (used for entity extraction + lemmatization)
RUN python -m spacy download en_core_web_sm

# Allow "sagemaker" as an embedding provider in mem0's config validator
RUN sed -i 's/"aws_bedrock",/"aws_bedrock", "sagemaker",/' \
    /usr/local/lib/python3.12/site-packages/mem0/embeddings/configs.py

# Collections must rank by raw dot product, not cosine, to match the Contriever
# scoring this benchmark is aligned against (an unnormalised dot product over
# mean-pooled vectors). The default is set in mem0/vector_stores/qdrant.py in
# this checkout; this check fails the build loudly if that ever regresses.
RUN grep -q "distance: Distance = Distance.DOT" \
        /usr/local/lib/python3.12/site-packages/mem0/vector_stores/qdrant.py

# Pre-download the Contriever weights so the first ingest does not stall
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('facebook/contriever')"

# History directory
RUN mkdir -p /app/history

COPY evaluation/docker/mem0/ /app/

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
