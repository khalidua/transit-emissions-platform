#!/usr/bin/env bash
set -eu
export PGHOST=127.0.0.1 PGPORT=18564 PGDATABASE=postgres PGUSER=$(id -un)
export TZ=UTC OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
dir=$(mktemp -d)
initdb -D "$dir/pg" --auth=trust --locale=C -E UTF8 >init.log
pg_ctl -D "$dir/pg" -l "$dir/log" -o "-k '' -p 18564 -c listen_addresses=127.0.0.1" start
trap 'kill $(jobs -pr) 2>/dev/null || true; pg_ctl -D "$dir/pg" stop' EXIT
start_server(){
    bash serve.sh >>backend.log 2>&1 &
    server=$!
    for i in {1..90}; do
        if curl -s -o /dev/null http://127.0.0.1:18565/; then return; fi
        kill -0 "$server"
        sleep .25
    done
    exit 1
}
start_server
if [[ "${1:-}" == network ]]; then
    python network.py
    psql -At -c "select lanes, count(distinct trip),md5(string_agg(trip||'/'||seq,',' order by trip,seq)) from runs join segments using(id) group by id,lanes"
    exit
fi
python infer.py >python.log 2>&1 &
if [[ "${1:-}" == verify ]]; then
    python verify.py
    kill "$server"
    wait "$server" || true
    start_server
    python verify.py restart
else
    echo "Open http://127.0.0.1:18565/ in your browser"
    wait "$server"
fi
