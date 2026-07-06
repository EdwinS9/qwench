#!/bin/bash
# Launch a qwench training run on RunPod, then ALWAYS terminate the pod.
#
#   bash deploy/runpod_deploy.sh "python training/forget_h2h.py --run_sft False"
#
# Defaults to a cheap A40 (48GB, ~$0.50/hr) — enough for full-FT 4B, ~⅓ the A100 cost.
# Sets a hard --stop-after backstop AND removes the pod when training finishes.
set -euo pipefail
cd "$(dirname "$0")/.."

CMD="${1:-python training/forget_h2h.py}"          # training command to run on the pod
GPU="${GPU:-NVIDIA A40}"                            # cheap 48GB; override e.g. GPU="NVIDIA A100-SXM4-80GB"
CLOUD="${CLOUD:-COMMUNITY}"                         # cheaper than SECURE
DISK="${DISK:-60}"                                  # container disk GB (smaller = easier to place)
# torch >= 2.5 required: current TRL uses torch.distributed.tensor.DTensor (absent in 2.4)
IMAGE="runpod/pytorch:1.0.7-cu1281-torch260-ubuntu2204"
KEY="$HOME/.runpod/ssh/runpodctl-ssh-key"
STOP_HOURS="${STOP_HOURS:-5}"                       # terminate-after backstop horizon
STOP_AT=$(date -u -v+"${STOP_HOURS}"H +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || date -u -d "+${STOP_HOURS} hours" +%Y-%m-%dT%H:%M:%SZ)

RUN_TS=$(date +%Y%m%d-%H%M%S)
SAVE_DIR="runs/$RUN_TS"

cleanup() {  # ALWAYS save results, THEN terminate the pod — even on error / Ctrl-C
    if [ -n "${POD_ID:-}" ]; then
        # 1. SAVE before destroying: pull the run log + any saved adapter back to runs/
        if [ -n "${IP:-}" ] && [ -n "${PORT:-}" ]; then
            mkdir -p "$SAVE_DIR"
            echo ">>> saving results to $SAVE_DIR/ before teardown"
            scp -o StrictHostKeyChecking=no -i "$KEY" -P "$PORT" \
                root@"$IP":/workspace/run.log "$SAVE_DIR/run.log" 2>/dev/null \
                && echo "    saved run.log" || echo "    (no run.log to save)"
            # pull any saved adapter dir (small for LoRA; full-FT models are skipped on the pod)
            scp -r -o StrictHostKeyChecking=no -i "$KEY" -P "$PORT" \
                root@"$IP":/workspace/qwench/out "$SAVE_DIR/out" 2>/dev/null \
                && echo "    saved out/" || true
        fi
        # 2. teardown — with retries: a transient DNS failure here must not orphan the pod
        echo ">>> terminating pod $POD_ID"
        for i in 1 2 3 4 5; do
            if runpodctl pod remove "$POD_ID" >/dev/null 2>&1; then break; fi
            echo "    pod remove failed (attempt $i/5) — retrying in 30s"; sleep 30
            [ "$i" = 5 ] && echo "ERROR: could not terminate $POD_ID — run: runpodctl pod remove $POD_ID"
        done
        echo ">>> verify (should be empty):"; runpodctl pod list 2>&1 | tr -d '\r' | head -3
    fi
}
trap cleanup EXIT INT TERM

# -- secrets (W&B from ~/.netrc, HF from .env) --------------------------------
WANDB_KEY=$(python3 -c "import re,os; t=open(os.path.expanduser('~/.netrc')).read() if os.path.exists(os.path.expanduser('~/.netrc')) else ''; m=re.search(r'machine api\.wandb\.ai.*?password\s+(\S+)', t, re.S); print(m.group(1) if m else '')")
HF_KEY=$(python3 -c "import re,os; t=open('.env').read() if os.path.exists('.env') else ''; m=re.search(r'^HF_TOKEN\s*=\s*(\S+)', t, re.M); print(m.group(1) if m else '')")
[ -z "$WANDB_KEY" ] && { echo "ERROR: no W&B key (run: .venv/bin/wandb login)"; exit 1; }

# -- launch -------------------------------------------------------------------
echo ">>> launching $GPU ($CLOUD), stop-after $STOP_AT"
POD_JSON=$(runpodctl pod create --name "qwench-run" --image "$IMAGE" \
    --gpu-id "$GPU" --gpu-count 1 --container-disk-in-gb "$DISK" \
    --cloud-type "$CLOUD" --ports "22/tcp,8888/http" --terminate-after "$STOP_AT" -o json)
POD_ID=$(echo "$POD_JSON" | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")
echo ">>> pod $POD_ID  (https://www.runpod.io/console/pods/$POD_ID)"

# -- wait for SSH -------------------------------------------------------------
echo -n ">>> waiting for SSH"
for _ in $(seq 1 60); do
    INFO=$(runpodctl pod get "$POD_ID" -o json 2>/dev/null || echo '{}')
    IP=$(echo "$INFO" | python3 -c "import sys,json; d=json.load(sys.stdin); s=d.get('ssh') or {}; print(s.get('ip',''))" 2>/dev/null)
    PORT=$(echo "$INFO" | python3 -c "import sys,json; d=json.load(sys.stdin); s=d.get('ssh') or {}; print(s.get('port',''))" 2>/dev/null)
    if [ -n "$IP" ] && ssh -o StrictHostKeyChecking=no -o ConnectTimeout=8 -i "$KEY" -p "$PORT" root@"$IP" true 2>/dev/null; then
        echo " ready ($IP:$PORT)"; break
    fi
    echo -n "."; sleep 10
done
[ -z "${IP:-}" ] || [ -z "${PORT:-}" ] && { echo "ERROR: pod never exposed SSH — aborting (trap tears it down)"; exit 1; }
SSH="ssh -o StrictHostKeyChecking=no -i $KEY -p $PORT root@$IP"

# -- upload repo --------------------------------------------------------------
echo ">>> uploading repo"
tar czf /tmp/qwench.tar.gz --exclude='.git' --exclude='.venv' --exclude='__pycache__' \
    --exclude='deploy' --exclude='*.pyc' -C "$(pwd)" .
scp -o StrictHostKeyChecking=no -i "$KEY" -P "$PORT" /tmp/qwench.tar.gz root@"$IP":/workspace/

# -- setup + detached run -------------------------------------------------------
# Training runs under nohup ON THE POD, so a local sleep / network blip cannot
# SIGHUP it. We then poll for the exit-code marker; each poll is a fresh ssh, so
# dropped connections just retry. The EXIT trap still tears the pod down when the
# poll loop finishes (or on Ctrl-C).
echo ">>> setup + launch (detached)"
$SSH "
set -eo pipefail
cd /workspace && mkdir -p qwench && tar xzf qwench.tar.gz -C qwench
ln -sf /workspace/qwench/data /root/data
pip install --quiet 'transformers>=4.51' 'trl>=1.0' peft accelerate datasets wandb bitsandbytes modal 2>&1 | tail -1
cd /workspace/qwench
export PYTHONPATH=/workspace/qwench WANDB_API_KEY='$WANDB_KEY' HF_TOKEN='$HF_KEY' TOKENIZERS_PARALLELISM=false
rm -f /workspace/EXIT
nohup bash -c 'set -o pipefail; ($CMD) 2>&1 | tee /workspace/run.log; echo \$? > /workspace/EXIT' \
    > /workspace/nohup.out 2>&1 &
echo '>>> training detached on pod (nohup)'
"

echo ">>> polling for completion (survives local sleep / network blips)"
RC=""
MISSES=0
while true; do
    RC=$($SSH "cat /workspace/EXIT 2>/dev/null" 2>/dev/null | tr -d '[:space:]') || true
    [ -n "$RC" ] && break
    # A failed status check can be a LOCAL network/DNS blip — require 10 consecutive
    # misses (~10 min) before concluding the pod is actually gone. (A single blip once
    # orphaned a live pod here.)
    if runpodctl pod get "$POD_ID" -o json >/dev/null 2>&1; then
        MISSES=0
    else
        MISSES=$((MISSES + 1))
        echo "    pod status check failed ($MISSES/10)"
        [ "$MISSES" -ge 10 ] && { echo "ERROR: pod unreachable 10 min — assuming gone (results on W&B)"; RC=lost; break; }
    fi
    sleep 60
done
echo ">>> training finished (exit code $RC) — results saved to $SAVE_DIR/, pod terminated by the EXIT trap"
[ "$RC" = "0" ] || { echo "WARNING: training did NOT succeed cleanly (exit $RC) — check $SAVE_DIR/run.log"; }
