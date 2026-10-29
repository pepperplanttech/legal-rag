#!/usr/bin/env bash
# Builds build/lambda.zip for the api.py Lambda (Python 3.13, x86_64).
# Contents: Linux wheels for deploy/requirements-lambda.txt, the app modules, and the two index files
# the retriever needs (chunks.jsonl, embeddings.npy). The embed cache is ingest-only and is left out.
set -euo pipefail
cd "$(dirname "$0")/.."

PY_VERSION=3.13
PLATFORM=manylinux2014_x86_64   # must match the Lambda's architecture (x86_64)
OUT=build/lambda
ZIP=build/lambda.zip

for f in index/chunks.jsonl index/embeddings.npy; do
  [[ -f $f ]] || { echo "Missing $f: run python ingest.py first." >&2; exit 1; }
done

rm -rf "$OUT" "$ZIP"
mkdir -p "$OUT/index"

# Download Linux binary wheels (numpy, pydantic-core) regardless of the OS we build on.
python3 -m pip install --quiet --target "$OUT" -r deploy/requirements-lambda.txt \
  --platform "$PLATFORM" --implementation cp --python-version "$PY_VERSION" --only-binary=:all:

cp api.py ask.py aws_clients.py config.py core.py retrieve.py "$OUT/"
cp index/chunks.jsonl index/embeddings.npy "$OUT/index/"

find "$OUT" -name "__pycache__" -type d -prune -exec rm -rf {} +
(cd "$OUT" && zip -qr9 ../lambda.zip .)

echo "Unzipped: $(du -sh "$OUT" | cut -f1)   Zip: $(du -h "$ZIP" | cut -f1)   (Lambda limits: 250MB unzipped, 50MB zip for direct upload)"
