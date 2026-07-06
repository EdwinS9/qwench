"""H2H — Full-FT SFT vs SDFT forgetting comparison, single GPU, paper protocol.

Both arms on the same model/data at forgetting-inducing intensity (lr 5e-5, the config
the forget-sweep showed loses ~20 MMLU pts by epoch 2), but each arm at its own
method-appropriate protocol, as the paper does (per-method hyperparameter selection):

  SFT   — proven forgetting baseline: batch 4, constant lr, 2 epochs.
  SDFT  — the paper's published recipe (arXiv:2601.19897 + official code
          github.com/idanshen/Self-Distillation):
            * teacher = EMA of the student (α/step, default 0.01) conditioned on the
              example's OWN gold demonstration (dataset = (x_i, c_i) pairs),
            * single on-policy rollout per example from the student, pure sampling
              (temp 1.0, no top-p/top-k truncation),
            * analytic per-token FORWARD KL(teacher ‖ student) — the official-code
              default that produced the paper's results (Eq. 1 writes reverse KL,
              but the README clarifies forward is what ran),
            * effective batch 32, cosine + warmup, grad-clip 1.0, 2 epochs.

MMLU + plan-success are snapped every half epoch (optimizer-step accounting — the
previous revision divided by micro-batches, so "epoch" labels were 4x off) and the
report includes both the FINAL and the BEST-plan-success checkpoint, matching the
paper's checkpoint-selection protocol.

    python training/forget_h2h.py                # RunPod / bare GPU box
    modal run training/forget_h2h.py             # Modal
"""

from __future__ import annotations

import math
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("transformers>=4.51", "trl>=1.0", "peft", "accelerate",
                 "datasets", "wandb", "torch")
    .add_local_dir(str(REPO / "qwench"), remote_path="/root/qwench")
    .add_local_dir(str(REPO / "schemas"), remote_path="/root/schemas")
    .add_local_dir(str(REPO / "training"), remote_path="/root/training")
    .add_local_dir(str(REPO / "data"), remote_path="/root/data")
)

app = modal.App("qwench-h2h", image=image)
hf_cache = modal.Volume.from_name("qwench-hf-cache", create_if_missing=True)


@app.function(gpu="A100-80GB", timeout=8 * 60 * 60,
              volumes={"/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_name("wandb-secret")])
def h2h(model_name: str, epochs: int, lr: float, mmlu_n: int, sdft_lr: float,
        sdft_ema: float, kl_direction: str, skip_tokens: int,
        run_sft: bool, run_sdft: bool):
    import copy
    import json
    import sys
    sys.path.insert(0, "/root")

    import logging
    import time

    import torch
    import wandb
    from datasets import Dataset, load_dataset

    # ------------------------------------------------------------------
    # guard: retry transient network errors (the #1 cause of killed runs)
    # ------------------------------------------------------------------
    def _retry(fn, name, max_tries=5):
        for attempt in range(1, max_tries + 1):
            try:
                return fn()
            except OSError as e:
                if attempt == max_tries:
                    raise
                logging.warning("%s failed (attempt %d/%d): %s — retrying in %ds",
                                name, attempt, max_tries, e, 2 ** attempt)
                time.sleep(2 ** attempt)
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments
    from trl import SFTConfig, SFTTrainer

    from qwench.prompts import student_messages, teacher_messages
    from qwench.sdft_loss import analytic_token_kl
    from training.common import (
        TrainConfig,
        evaluate,
        load_examples,
        load_tokenizer,
        response_logits,
    )
    from training.general_eval import mmlu_accuracy

    # --- shared setup -----------------------------------------------------------

    SFT_BATCH, SFT_ACCUM = 4, 1    # proven forgetting config (forget-sweep)
    SDFT_BATCH, SDFT_ACCUM = 4, 8  # paper protocol: effective batch 32

    def render(msg):
        return tok.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    cfg = TrainConfig(method="sdft", model=model_name, epochs=epochs, lr=lr,
                      use_lora=False, batch_size=SDFT_BATCH, ema_alpha=sdft_ema)
    tok = load_tokenizer(model_name)
    train_rows = load_examples("train")
    heldout = load_examples("heldout")

    mmlu_ds = _retry(lambda: load_dataset("cais/mmlu", "all", split="test"),
                     "load_dataset(mmlu)")
    mmlu_ds = mmlu_ds.shuffle(seed=0).select(range(mmlu_n))
    mmlu_items = [{"question": r["question"], "choices": r["choices"],
                    "answer": r["answer"]} for r in mmlu_ds]

    def _live_metrics():
        # own step axes -> immune to W&B's monotonic-step dropping when the trainer
        # also logs (its callback logs without step=, auto-incrementing the counter)
        wandb.define_metric("forget/step")
        wandb.define_metric("forget/*", step_metric="forget/step")
        wandb.define_metric("micro/step")
        wandb.define_metric("micro/*", step_metric="micro/step")

    def snap(m, step, tag, trail=None):
        acc = mmlu_accuracy(m, tok, mmlu_items)
        metrics, samples = evaluate(m, tok, heldout, cfg)
        plan = metrics["eval/plan_success"]
        fails = {k.rsplit("/", 1)[-1]: round(v, 3)
                 for k, v in metrics.items() if k.startswith("eval/fail/")}
        print(f"[{tag}] step={step} mmlu={acc:.3f} plan_success={plan:.3f} fails={fails}")
        if plan < 0.2 and samples:
            # a collapse is a *what is it generating now* question — show one
            print(f"[{tag}] sample gen: {samples[0][2][:400]!r}")
        if wandb.run is not None:
            wandb.log({"forget/mmlu": acc, "forget/plan_success": plan, "forget/step": step,
                       **{f"forget/fail_{k}": v for k, v in fails.items()}})
        if trail is not None:
            trail.append({"step": step, "mmlu": acc, "plan": plan, "fails": fails})
        return acc, plan

    def fresh_model():
        m = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
        m.config.use_cache = False
        return m

    @torch.no_grad()
    def _gen_batch(model_obj, prompts, max_new):
        """On-policy rollout: PURE sampling (temp 1.0, no truncation), per the official
        implementation. top_k=0/min_p=0 explicitly, or Qwen3's generation_config.json
        silently injects top_k=20 and skews the rollout distribution off-policy."""
        device = next(model_obj.parameters()).device
        eos = tok.eos_token_id
        gk: dict = {"max_new_tokens": max_new, "use_cache": True,
                    "pad_token_id": tok.pad_token_id, "do_sample": True,
                    "temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
        prev = tok.padding_side
        tok.padding_side = "left"
        outs = []
        try:
            for k in range(0, len(prompts), 16):
                enc = tok(prompts[k:k + 16], return_tensors="pt", padding=True,
                          add_special_tokens=False).to(device)
                gen_rows = model_obj.generate(**enc, **gk)
                for row in gen_rows[:, enc.input_ids.shape[1]:].tolist():
                    cont = []
                    for t in row:
                        cont.append(t)
                        if t == eos:
                            break
                    outs.append(cont)
            return outs
        finally:
            tok.padding_side = prev

    # --- base ------------------------------------------------------------------

    bm = fresh_model().eval()
    base_mmlu, base_plan = snap(bm, 0, "base")
    del bm
    torch.cuda.empty_cache()

    results = {}

    def _steps_per_epoch(batch, accum):
        return max(1, math.ceil(len(train_rows) / (batch * accum)))

    # ============================================================================
    # SFT  (the forgetting baseline — proven config: ~20-pt MMLU drop by epoch 2)
    # ============================================================================
    if run_sft:
        print("\n=== SFT ===\n")
        spe = _steps_per_epoch(SFT_BATCH, SFT_ACCUM)
        snap_every = max(1, spe // 2)
        sft_conf = {"arm": "sft", "model": model_name, "lr": lr, "epochs": epochs,
                    "batch": SFT_BATCH, "accum": SFT_ACCUM, "schedule": "constant"}
        _retry(lambda: wandb.init(project="qwench-h2h", name="sft", config=sft_conf,
                                  tags=["sft", "fullft"], reinit=True), "wandb.init(sft)")
        _live_metrics()
        m = fresh_model()
        ds = Dataset.from_list([
            {"prompt": render(student_messages(r)),
             "completion": json.dumps(r["target"]) + tok.eos_token}
            for r in train_rows
        ])
        trail = []

        class SftSnap(TrainerCallback):
            def on_step_end(self, args, state, control, model=None, **kw):
                if state.global_step % snap_every == 0:
                    snap(model, state.global_step, "sft", trail)

        trainer = SFTTrainer(model=m, args=SFTConfig(
            output_dir="/tmp/sft", num_train_epochs=epochs,
            per_device_train_batch_size=SFT_BATCH, gradient_accumulation_steps=SFT_ACCUM,
            learning_rate=lr, lr_scheduler_type="constant", warmup_ratio=0.0,
            logging_steps=1, bf16=True, max_length=cfg.max_len, gradient_checkpointing=True,
            report_to="wandb", run_name="sft-h2h", save_strategy="no",
            remove_unused_columns=False,
        ), train_dataset=ds, processing_class=tok, callbacks=[SftSnap()])
        trainer.train()
        if not trail or trail[-1]["step"] != trainer.state.global_step:
            snap(m, trainer.state.global_step, "sft-final", trail)
        results["sft"] = trail
        wandb.finish()
        del m, trainer
        torch.cuda.empty_cache()

    # ============================================================================
    # SDFT  (paper protocol — see module docstring)
    # ============================================================================
    if run_sdft:
        print("\n=== SDFT (paper protocol) ===\n")
        spe = _steps_per_epoch(SDFT_BATCH, SDFT_ACCUM)
        snap_every = max(1, spe // 2)
        sdft_conf = {"arm": "sdft", "model": model_name, "lr": sdft_lr, "epochs": epochs,
                     "batch": SDFT_BATCH, "accum": SDFT_ACCUM, "schedule": "cosine+warmup",
                     "ema_alpha": sdft_ema, "kl_direction": kl_direction,
                     "skip_tokens": skip_tokens, "rollout": "temp1.0-untruncated",
                     "demo": "same-example-gold"}
        _retry(lambda: wandb.init(project="qwench-h2h", name="sdft", config=sdft_conf,
                                  tags=["sdft", "fullft", "paper-protocol"], reinit=True),
               "wandb.init(sdft)")
        _live_metrics()
        model = fresh_model()
        teacher = copy.deepcopy(model).eval().requires_grad_(False)
        trail = []

        class SdftSnap(TrainerCallback):
            peak = 0.0

            def on_step_end(self, args, state, control, model=None, **kw):
                if state.global_step % snap_every == 0:
                    _, plan = snap(model, state.global_step, "sdft", trail)
                    self.peak = max(self.peak, plan)
                    # collapse guard: peaked then cratered -> abort, don't burn GPU
                    if self.peak >= 0.5 and plan < 0.1:
                        print(f"[sdft] COLLAPSE detected (peak={self.peak:.2f}, "
                              f"now={plan:.2f}) — stopping early.")
                        control.should_training_stop = True

        class SDFTTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kw):
                batch = inputs["batch"]
                losses, clens = [], []

                # 1. single on-policy rollout per example (student, no demo)
                prompts = [render(student_messages(ex)) for ex in batch]
                conts = _gen_batch(model, prompts, cfg.max_new_tokens)
                items = [(tok(p, add_special_tokens=False).input_ids, c, ex)
                         for p, c, ex in zip(prompts, conts, batch, strict=True) if c]

                # 2. student scoring (grad flows)
                s_l = [(response_logits(model, pid, c, cfg.max_len), c)
                       for pid, c, _ in items]

                # 3. teacher scoring (EMA teacher + the example's OWN gold demo)
                with torch.no_grad():
                    t_pids = [tok(render(teacher_messages(ex)),
                                  add_special_tokens=False).input_ids
                              for _, _, ex in items]
                    t_l = [(response_logits(teacher, tp, c, cfg.max_len), c)
                           for tp, (_, c) in zip(t_pids, s_l, strict=True)]

                # 4. analytic per-token KL (forward by default — official-code setting)
                for (sl, c), (tl, _) in zip(s_l, t_l, strict=True):
                    if sl is None or tl is None:
                        continue
                    mask = torch.ones(1, len(c), device=sl.device)
                    if skip_tokens > 0:  # paper §4.5 first-token heuristic (default off)
                        mask[:, :skip_tokens] = 0.0
                    losses.append(analytic_token_kl(sl.unsqueeze(0), tl.unsqueeze(0),
                                                    mask, direction=kl_direction))
                    clens.append(len(c))

                if losses:
                    loss = torch.stack(losses).mean()
                else:
                    loss = sum(p.sum() for p in model.parameters()
                               if p.requires_grad) * 0.0
                self._kl = loss.item()
                self._diag = {
                    "rollout/usable_frac": len(losses) / max(len(batch), 1),
                    "rollout/cont_len_mean": (sum(clens) / len(clens)) if clens else 0.0,
                }
                # per-micro-batch stream (~every rollout, not every optimizer step) so
                # the dashboard moves at ~10s cadence during the slow SDFT arm
                self._micro = getattr(self, "_micro", 0) + 1
                if wandb.run is not None:
                    wandb.log({"micro/kl": self._kl, **{f"micro/{k.split('/')[1]}": v
                               for k, v in self._diag.items()}, "micro/step": self._micro})
                return loss

            def log(self, logs, *a, **k):
                if getattr(self, "_kl", None) is not None:
                    logs["train/sdft_kl"] = self._kl
                logs.update(getattr(self, "_diag", {}))
                super().log(logs, *a, **k)

        class EmaCb(TrainerCallback):
            def on_step_end(self, args, state, control, model=None, **kw):
                # ϕ ← (1-α)·ϕ + α·θ after every optimizer step (paper Alg. 1;
                # official main.py: α=0.01, sync every step)
                for pt, ps in zip(teacher.parameters(), model.parameters(), strict=True):
                    pt.data.mul_(1 - sdft_ema).add_(ps.data.detach(), alpha=sdft_ema)

        def collate(f):
            return {"batch": f}

        trainer = SDFTTrainer(model=model, args=TrainingArguments(
            output_dir="/tmp/sdft", num_train_epochs=epochs,
            per_device_train_batch_size=SDFT_BATCH, gradient_accumulation_steps=SDFT_ACCUM,
            learning_rate=sdft_lr, lr_scheduler_type="cosine", warmup_ratio=0.1,
            max_grad_norm=1.0,
            logging_steps=2, bf16=True, report_to="wandb", run_name="sdft-h2h",
            save_strategy="no", remove_unused_columns=False,
        ), data_collator=collate, train_dataset=train_rows,
            callbacks=[EmaCb(), SdftSnap()])
        trainer.train()
        if not trail or trail[-1]["step"] != trainer.state.global_step:
            snap(model, trainer.state.global_step, "sdft-final", trail)
        results["sdft"] = trail
        wandb.finish()

    return _report(results, base_mmlu, base_plan, model_name)


def _report(results, base_mmlu, base_plan, model_name):
    print("\n=== H2H FORGETTING (final AND best-plan checkpoint, paper protocol) ===")
    print(f"model: {model_name}  base mmlu={base_mmlu:.3f}  base plan={base_plan:.3f}")
    out = {"base": {"mmlu": base_mmlu, "plan": base_plan}}
    for name, trail in results.items():
        if not trail:
            continue
        final = trail[-1]
        best = max(trail, key=lambda s: s["plan"])
        out[name] = {"final": final, "best": best, "trail": trail}
        print(f"  {name:>4} final: step={final['step']} plan={final['plan']:.3f} "
              f"mmlu={final['mmlu']:.3f} ({final['mmlu'] - base_mmlu:+.3f})")
        print(f"  {name:>4} best : step={best['step']} plan={best['plan']:.3f} "
              f"mmlu={best['mmlu']:.3f} ({best['mmlu'] - base_mmlu:+.3f})")
    return out


@app.local_entrypoint()
def main(model_name: str = "Qwen/Qwen3-4B", epochs: int = 2, lr: float = 5e-5,
         mmlu_n: int = 200, sdft_lr: float = 5e-5, sdft_ema: float = 0.01,
         kl_direction: str = "forward", skip_tokens: int = 0,
         run_sft: bool = True, run_sdft: bool = True):
    print(h2h.remote(model_name, epochs, lr, mmlu_n, sdft_lr, sdft_ema,
                     kl_direction, skip_tokens, run_sft, run_sdft))


# Direct invocation on a raw GPU box (RunPod): run the function body via Modal's
# `.local()` — no Modal infra needed, just the SDK installed.
if __name__ == "__main__":
    import argparse

    def _bool(x):
        return str(x).lower() not in ("false", "0", "no")

    ap = argparse.ArgumentParser()
    ap.add_argument("--model_name", default="Qwen/Qwen3-4B")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)        # SFT LR (forgetting-inducing)
    ap.add_argument("--mmlu_n", type=int, default=200)
    ap.add_argument("--sdft_lr", type=float, default=5e-5)   # paper sweep {5e-6,1e-5,5e-5}
    ap.add_argument("--sdft_ema", type=float, default=0.01)  # official main.py: 0.01/step
    ap.add_argument("--kl_direction", default="forward", choices=["forward", "reverse"])
    ap.add_argument("--skip_tokens", type=int, default=0)    # paper §4.5 heuristic, off
    ap.add_argument("--run_sft", type=_bool, default=True)
    ap.add_argument("--run_sdft", type=_bool, default=True)
    a = ap.parse_args()
    h2h.local(a.model_name, a.epochs, a.lr, a.mmlu_n, a.sdft_lr, a.sdft_ema,
              a.kl_direction, a.skip_tokens, a.run_sft, a.run_sdft)
