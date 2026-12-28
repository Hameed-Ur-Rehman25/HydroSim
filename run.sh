#!/bin/sh
# Builds HydroSim, starts the solver and the web page. Ctrl-C stops both.
# Usage: ./run.sh [street|dam|river]      Options: N=256 RANKS=4 THREADS=1 PORT=8765
cd "$(dirname "$0")" || exit 1
[ -d .tools/mpi/bin ] && PATH=$PWD/.tools/mpi/bin:$PATH
make hydro || exit 1
PORT=${PORT:-8765}
python3 serve.py "$PORT" & server=$!
trap 'kill $server 2>/dev/null' EXIT INT TERM
if [ -z "$NO_OPEN" ]; then (sleep 2; open "http://127.0.0.1:$PORT/web/" 2>/dev/null) & fi
mpirun -np "${RANKS:-4}" ./hydro "${N:-256}" 0 "${THREADS:-1}" "${1:-street}"
