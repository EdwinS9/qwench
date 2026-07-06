#!/bin/bash
# Re-attach lifecycle monitoring to an already-running qwench pod (e.g. after the
# original deploy script died from a network blip / reboot). Polls for the training
# exit marker, saves results, then terminates the pod. Tolerates transient API/ssh
# failures: only gives up after 10 consecutive minutes of confirmed pod absence.
#
#   bash deploy/runpod_resume.sh [pod-id]     # pod-id optional if exactly one pod runs
set -uo pipefail
cd "$(dirname "$0")/.."

KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
POD_ID="${1:-$(runpodctl pod list 2>/dev/null | tr -d '\r' | python3 -c \
    "import sys,json; ps=json.load(sys.stdin); print(ps[0]['id'] if len(ps)==1 else '')")}"
[ -z "$POD_ID" ] && { echo "usage: $0 <pod-id> (auto-detect works only with exactly 1 pod)"; exit 1; }

INFO=$(runpodctl pod get "$POD_ID" -o json | tr -d '\r')
IP=$(echo "$INFO" | python3 -c "import sys,json; print((json.load(sys.stdin).get('ssh') or {}).get('ip',''))")
PORT=$(echo "$INFO" | python3 -c "import sys,json; print((json.load(sys.stdin).get('ssh') or {}).get('port',''))")
SSH="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -i $KEY -p $PORT root@$IP"

RUN_TS=$(date +%Y%m%d-%H%M%S)
SAVE_DIR="runs/$RUN_TS"

teardown() {
    echo ">>> saving results to $SAVE_DIR/"
    mkdir -p "$SAVE_DIR"
    scp -o StrictHostKeyChecking=no -i "$KEY" -P "$PORT" \
        root@"$IP":/workspace/run.log "$SAVE_DIR/run.log" 2>/dev/null \
        && echo "    saved run.log" || echo "    (no run.log to save)"
    scp -r -o StrictHostKeyChecking=no -i "$KEY" -P "$PORT" \
        root@"$IP":/workspace/qwench/out "$SAVE_DIR/out" 2>/dev/null \
        && echo "    saved out/" || true
    for i in 1 2 3 4 5; do  # terminate with retries — a DNS blip must not orphan the pod
        if runpodctl pod remove "$POD_ID" >/dev/null 2>&1; then
            echo ">>> pod $POD_ID terminated"; return 0
        fi
        echo "    pod remove failed (attempt $i/5) — retrying in 30s"; sleep 30
    done
    echo "ERROR: could not terminate pod $POD_ID — REMOVE IT MANUALLY: runpodctl pod remove $POD_ID"
    return 1
}
trap teardown EXIT INT TERM

echo ">>> monitoring pod $POD_ID ($IP:$PORT) for training completion"
MISSES=0
while true; do
    RC=$($SSH "cat /workspace/EXIT 2>/dev/null" 2>/dev/null | tr -d '[:space:]') && MISSES=0
    if [ -n "${RC:-}" ]; then
        echo ">>> training finished (exit code $RC)"
        [ "$RC" = "0" ] || echo "WARNING: training did NOT succeed cleanly (exit $RC)"
        exit 0   # trap saves results + terminates
    fi
    # ssh gave no marker; distinguish "still training" from "pod gone"
    if ! runpodctl pod get "$POD_ID" -o json >/dev/null 2>&1; then
        MISSES=$((MISSES + 1))
        echo "    pod status check failed ($MISSES/10) — could be a local network blip"
        if [ "$MISSES" -ge 10 ]; then
            echo "ERROR: pod $POD_ID unreachable for 10 consecutive minutes — assuming gone."
            trap - EXIT; exit 1
        fi
    else
        MISSES=0
    fi
    sleep 60
done
