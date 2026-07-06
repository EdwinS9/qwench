#!/bin/bash
# Attach to the live training log of the running qwench pod — the tqdm bars render
# in YOUR terminal. Ctrl-C detaches the view only; training (nohup'd on the pod)
# keeps running. Reconnects automatically if the stream drops.
#
#   bash deploy/runpod_watch.sh
set -euo pipefail

KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"

POD=$(runpodctl pod list 2>/dev/null | tr -d '\r' | python3 -c \
    "import sys,json; ps=json.load(sys.stdin); print(ps[0]['id'] if ps else '')")
[ -z "$POD" ] && { echo "no running pod — nothing to watch"; exit 1; }

INFO=$(runpodctl pod get "$POD" -o json | tr -d '\r')
IP=$(echo "$INFO" | python3 -c "import sys,json; print((json.load(sys.stdin).get('ssh') or {}).get('ip',''))")
PORT=$(echo "$INFO" | python3 -c "import sys,json; print((json.load(sys.stdin).get('ssh') or {}).get('port',''))")
[ -z "$IP" ] && { echo "pod $POD has no ssh endpoint yet — try again in a minute"; exit 1; }

trap 'echo; echo ">>> detached — training keeps running on the pod"; exit 0' INT

echo ">>> attaching to pod $POD ($IP:$PORT) — Ctrl-C detaches, training keeps running"
while true; do
    ssh -o StrictHostKeyChecking=no -o ConnectTimeout=10 -i "$KEY" -p "$PORT" root@"$IP" \
        "tail -n 40 -f /workspace/run.log" || true
    # stream ended: either a network blip (reconnect) or the pod is gone (done)
    runpodctl pod get "$POD" -o json >/dev/null 2>&1 \
        || { echo ">>> pod $POD is gone (run finished and was torn down)"; exit 0; }
    echo ">>> stream dropped — reconnecting in 5s"
    sleep 5
done
