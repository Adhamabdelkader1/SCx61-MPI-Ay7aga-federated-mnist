#!/usr/bin/env bash
# One menu for the live demo. Run it on the HOST (WSL), from the repo root.
#   bash demo.sh        -> interactive menu
#   bash demo.sh 3      -> run step 3 directly
# Every entry is the same command the README documents; nothing is hidden.
set -uo pipefail
cd "$(dirname "$0")" || exit 1

EXEC="docker compose exec -T -u student -w /home/student/app node0"

SERIAL="$EXEC python3 src/serial/train_centralized.py \
  --subset 50000 --test-subset 10000 --rounds 8 --local-epochs 3 --seed 42"

FED="$EXEC mpirun --hostfile src/distributed/hostfile -n 6 \
  python3 src/distributed/fedavg_mpi.py \
  --preset 5class --clients 5 --rounds 8 --subset 50000 --test-subset 10000 \
  --participation 0.8 --local-epochs 3 --seed 42"

TEST="$EXEC python3 tests/test_correctness.py"

EXT="$EXEC python3 benchmarks/run_extension.py --mode serial \
  --rounds 60 --local-epochs 2 \
  --alphas '0.05 0.1 0.3 1 10 1000'"
menu() {
  cat <<'MENU'
==============================================
 SCx61 federated MNIST - demo menu
==============================================
  1  bring the cluster up (3 nodes, healthy)
  2  serial centralized baseline (timed)
  3  federated run over MPI (5 clients)
  4  correctness gate (oracle vs MPI -> PASS)
  5  extension sweep, full (6 alphas + IID, ~3 min)
  6  cluster down
  q  quit
==============================================
MENU
}

need_cluster() {
  if ! docker compose ps --status running --format '{{.Name}}' 2>/dev/null | grep -q .; then
    echo "The cluster is not running. Pick 1 first."
    return 1
  fi
}

run_step() {
  case "$1" in
    1) echo ">> bringing the cluster up"; docker compose up -d --build; docker compose ps ;;
    2) need_cluster || return 1
       echo ">> serial centralized baseline"; eval "$SERIAL" ;;
    3) need_cluster || return 1
       echo ">> federated run over MPI, 1 server + 5 clients"; eval "$FED" ;;
    4) need_cluster || return 1
       echo ">> correctness gate"; eval "$TEST" ;;
    5) need_cluster || return 1
       echo ">> quick extension sweep "; eval "$EXT" ;;
    6) echo ">> shutting the cluster down"; docker compose down ;;
    q|Q) return 9 ;;
    *) echo "Unknown choice: $1" ; return 1 ;;
  esac
}

if [ $# -ge 1 ]; then
  run_step "$1"
  exit $?
fi

while true; do
  menu
  printf 'pick a number: '
  read -r choice || exit 0
  run_step "$choice"
  status=$?
  [ "$status" -eq 9 ] && exit 0
  echo
  printf 'press Enter for the menu again...'
  read -r _ || exit 0
done
