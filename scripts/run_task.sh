#!/usr/bin/env bash
set -euo pipefail
TASK="${1:-task}"; MODE="${2:-oracle}"; TASK="${TASK%/}"
NAME="recover-sensor-failure-rates"; IMAGE="agent-eval/${NAME}:local"; CONTAINER="pg-${NAME}-$$"
[ -d "$TASK/environment" ] || { echo "no environment/ under $TASK" >&2; exit 2; }
cleanup() { docker rm -f "$CONTAINER" >/dev/null 2>&1 || true; }
trap cleanup EXIT
echo "==> building $IMAGE"; docker build -q -t "$IMAGE" "$TASK/environment" >/dev/null
echo "==> starting container ($MODE)"; docker run -d --name "$CONTAINER" --cpus 2 --memory 4g "$IMAGE" sleep infinity >/dev/null
if [ "$MODE" = oracle ]; then
  echo "==> solver phase (tests/ not present)"; docker cp "$TASK/solution/." "$CONTAINER:/solution" >/dev/null
  docker exec "$CONTAINER" bash /solution/solve.sh
fi
echo "==> verifier phase"; docker cp "$TASK/tests/." "$CONTAINER:/tests" >/dev/null
docker exec "$CONTAINER" bash /tests/test.sh
REWARD="$(docker exec "$CONTAINER" cat /logs/verifier/reward.txt 2>/dev/null || echo 0)"
echo "==> reward: $REWARD"
case "$MODE" in oracle) [ "$REWARD" = 1 ];; nop) [ "$REWARD" = 0 ];; *) echo "mode must be oracle or nop" >&2; exit 2;; esac
echo "==> OK"
