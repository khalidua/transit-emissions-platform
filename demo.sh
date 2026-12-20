#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/poc"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ ! -f data/trained.bin || ! -f data/sample.zip || ! -f data/intervals.csv ]]; then
    python prepare.py
fi
if [[ ! -d jars ]]; then python jars.py; fi
sha256sum --quiet -c jars.sha256
if [[ ! -d ui/node_modules ]]; then npm ci --prefix ui; fi
(cd ui && ./node_modules/.bin/vite build)
export DEMO_ADMIN=$(python -c 'import secrets;print(secrets.token_urlsafe(20))')
export DEMO_ANALYST=$(python -c 'import secrets;print(secrets.token_urlsafe(12))')
if [[ $# -eq 0 ]]; then printf 'Analyst password for this session  %s\n' "$DEMO_ANALYST"; fi
exec bash run.sh "$@"
