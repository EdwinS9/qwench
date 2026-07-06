"""Sequential-rounds driver for the evolving-dynamics continual-learning benchmark.

The world reveals one trait rule per round (qwench/dynamics.py). The model trains on
each round's demonstrations EXEMPLAR-FREE (round r sees only round-r data, continuing
from the round r-1 weights) and is evaluated after every round on the full battery:

  - acquisition + retention: every round's heldout (the CL matrix; row 0 = base model)
  - unseen-object split      (rule bound to the trait, not the object token?)
  - semantic-inference split (rule bound to the concept, not the traits field?)
  - composition split        (do two stored rules compose in one plan?)
  - base competence          (original 4-family heldout) and MMLU-200

Arms:
  sft       — sequential full fine-tuning (hypothesis: later rounds overwrite earlier)
  sdft      — paper-recipe self-distillation; teacher hard-copied from the student at
              each round start (it must carry rounds < r), EMA within the round
              (hypothesis: consolidates)
  adapters  — CLARE-style isolation baseline: one LoRA per round on the frozen base,
              oracle/lexical routing at eval (hypothesis: aces retention, fails
              composition and semantic)

    python training/forget_rounds.py --arm sdft                      # RunPod / bare GPU
    modal run training/forget_rounds.py --arm sdft                   # Modal
    # rog smoke:
    python training/forget_rounds.py --arm sdft --model_name Qwen/Qwen3-0.6B \
        --rounds 2 --train_limit 16 --eval_limit 8 --mmlu_n 25 --base_eval_n 8 \
        --batch 1 --accum 4 --max_new_tokens 192
"""

from __future__ import annotations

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

app = modal.App("qwench-rounds", image=image)
hf_cache = modal.Volume.from_name("qwench-hf-cache", create_if_missing=True)

MAX_LEN = 2048
ARM_DEFAULTS = {  # (epochs_per_round, batch, accum, lr)
    "sft": (2, 4, 1, 5e-5),
    "sdft": (5, 4, 4, 1e-5),
    "adapters": (3, 4, 1, 1e-4),
}


@app.function(gpu="A100-80GB", timeout=10 * 60 * 60,
              volumes={"/root/.cache/huggingface": hf_cache},
              secrets=[modal.Secret.from_name("wandb-secret")])
def rounds(arm: str, model_name: str, n_rounds: int, epochs_per_round: int,
           batch: int, accum: int, lr: float, sdft_ema: float, kl_direction: str,
           skip_tokens: int, teacher_mode: str, mmlu_n: int, base_eval_n: int,
           eval_limit: int, train_limit: int, battery: str, comp_variants: str,
           max_new_tokens: int, seed: int, out_dir: str, wandb_project: str,
           run_name: str):
    import copy
    import json
    import logging
    import sys
    import time
    sys.path.insert(0, "/root")

    import torch
    import wandb
    from datasets import Dataset, load_dataset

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

    from peft import get_peft_model
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments
    from trl import SFTConfig, SFTTrainer

    from qwench.clmetrics import cl_metrics
    from qwench.dynamics import ROUNDS, SOLVABLE_PAIRS, TRAITS, comp_family
    from qwench.grade import grade
    from qwench.prompts import render_chat, student_messages, teacher_messages
    from qwench.sdft_loss import analytic_token_kl
    from training.common import (
        TrainConfig,
        data_root,
        generate_batched,
        load_jsonl,
        load_tokenizer,
        lora_config,
        response_logits,
    )
    from training.general_eval import mmlu_accuracy

    assert arm in ARM_DEFAULTS, f"unknown arm {arm!r}"
    d_epochs, d_batch, d_accum, d_lr = ARM_DEFAULTS[arm]
    epochs_per_round = epochs_per_round or d_epochs
    batch = batch or d_batch
    accum = accum or d_accum
    lr = lr or d_lr

    tok = load_tokenizer(model_name)
    cfg = TrainConfig(method=arm, model=model_name, use_lora=(arm == "adapters"),
                      batch_size=batch, max_new_tokens=max_new_tokens)
    droot = data_root() / "dynamics"
    traits = [TRAITS[t] for t in ROUNDS][:n_rounds]

    def _cap(rows, n):
        return rows[:n] if n else rows

    round_train = {t.round: _cap(load_jsonl(droot / f"round{t.round}_{t.name}.train.jsonl"),
                                 train_limit) for t in traits}
    round_held = {t.round: _cap(load_jsonl(droot / f"round{t.round}_{t.name}.heldout.jsonl"),
                                eval_limit) for t in traits}
    round_unseen = {t.round: _cap(load_jsonl(droot / f"round{t.round}_{t.name}.unseen.jsonl"),
                                  eval_limit) for t in traits}
    round_sem = {t.round: _cap(load_jsonl(droot / f"round{t.round}_{t.name}.semantic.jsonl"),
                               eval_limit) for t in traits}
    comp_rows = {}
    for a, b in SOLVABLE_PAIRS:
        ra, rb = TRAITS[a].round, TRAITS[b].round
        if ra <= n_rounds and rb <= n_rounds:
            comp_rows[(a, b)] = _cap(load_jsonl(droot / f"comp_{a}_{b}.eval.jsonl"),
                                     eval_limit)
    base_rows = _cap(load_jsonl(data_root() / "heldout.jsonl"), base_eval_n)

    mmlu_ds = _retry(lambda: load_dataset("cais/mmlu", "all", split="test"),
                     "load_dataset(mmlu)")
    mmlu_ds = mmlu_ds.shuffle(seed=0).select(range(mmlu_n))
    mmlu_items = [{"question": r["question"], "choices": r["choices"],
                   "answer": r["answer"]} for r in mmlu_ds]

    def render(msg):
        return tok.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

    # --- eval machinery -------------------------------------------------------

    @torch.no_grad()
    def eval_rows(model_obj, rows) -> dict:
        """Greedy-generate + grade a row list; returns per-family accuracy + stages."""
        if not rows:
            return {}
        model_obj.eval()
        prompts = [render(student_messages(ex)) for ex in rows]
        conts = generate_batched(model_obj, tok, prompts,
                                 max_new_tokens=max_new_tokens, do_sample=False)
        per_fam: dict[str, list[bool]] = {}
        stages: dict[str, int] = {}
        for ex, cont in zip(rows, conts, strict=True):
            v = grade(ex, tok.decode(cont, skip_special_tokens=True))
            per_fam.setdefault(ex["task_family"], []).append(v["success"])
            if not v["success"]:
                stages[v["stage"]] = stages.get(v["stage"], 0) + 1
        out = {fam: sum(oks) / len(oks) for fam, oks in per_fam.items()}
        out["_stages"] = stages
        return out

    def battery_rows(after_round: int) -> dict[str, list]:
        """Which eval sets to run at this snapshot (battery='auto' restricts the
        secondary splits mid-run; base row 0 and the final row get everything)."""
        full = battery == "full" or after_round in (0, n_rounds)
        upto = n_rounds if full else after_round
        sets: dict[str, list] = {"held": [ex for r in range(1, n_rounds + 1)
                                          for ex in round_held[r]]}
        sets["unseen"] = [ex for r in range(1, upto + 1) for ex in round_unseen[r]]
        sets["semantic"] = [ex for r in range(1, upto + 1) for ex in round_sem[r]]
        sets["comp"] = [ex for (a, b), rows_ in comp_rows.items()
                        if full or (TRAITS[a].round <= upto and TRAITS[b].round <= upto)
                        for ex in rows_]
        sets["base"] = base_rows
        return sets

    matrix: list[list[float]] = []          # rows: base + after each round
    snaps: list[dict] = []
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results_file = out_path / f"rounds_{arm}{('_' + run_name) if run_name else ''}.json"

    def snap(model_obj, after_round: int, route_fn=None, extra_eval=None):
        sets = battery_rows(after_round)
        fams: dict[str, float] = {}
        stages: dict[str, int] = {}
        for name, rows_ in sets.items():
            if not rows_:
                continue
            if route_fn is None:
                res = eval_rows(model_obj, rows_)
            else:
                res = extra_eval(rows_)  # adapters arm groups by routed adapter
            stages_part = res.pop("_stages", {})
            for k, v in stages_part.items():
                stages[k] = stages.get(k, 0) + v
            fams.update(res)
        mmlu = (mmlu_disable_adapter() if route_fn is not None
                else mmlu_accuracy(model_obj, tok, mmlu_items))
        row = [fams.get(TRAITS[t].family, 0.0) for t in ROUNDS[:n_rounds]]
        matrix.append(row)
        base_plan = (sum(fams.get(f, 0.0) for f in ("pick_and_place", "open_close",
                                                    "push", "stack")) / 4
                     if any(f in fams for f in ("pick_and_place", "open_close",
                                                "push", "stack")) else 0.0)
        rec = {"after_round": after_round, "families": fams, "mmlu": mmlu,
               "base_plan": base_plan, "matrix_row": row, "fail_stages": stages}
        snaps.append(rec)
        print(f"[{arm}] after_round={after_round} row={['%.2f' % x for x in row]} "
              f"mmlu={mmlu:.3f} base={base_plan:.3f}")
        print(f"[{arm}]   families: { {k: round(v, 3) for k, v in fams.items()} }")
        if wandb.run is not None:
            log = {"rounds/round": after_round, "rounds/mmlu": mmlu,
                   "rounds/base_plan": base_plan}
            for j, t in enumerate(ROUNDS[:n_rounds]):
                log[f"rounds/acc_r{j + 1}_{t}"] = row[j]
            for fam, v in fams.items():
                if fam.endswith("_unseen") or fam.endswith("_semantic") \
                        or fam.startswith("dyn_comp_"):
                    log[f"rounds/{fam}"] = v
            wandb.log(log)
        results_file.write_text(json.dumps(
            {"arm": arm, "model": model_name, "config": conf, "snaps": snaps,
             "matrix": matrix}, indent=2))
        return rec

    # --- W&B -------------------------------------------------------------------

    conf = {"arm": arm, "model": model_name, "rounds": n_rounds,
            "epochs_per_round": epochs_per_round, "batch": batch, "accum": accum,
            "lr": lr, "sdft_ema": sdft_ema, "kl_direction": kl_direction,
            "skip_tokens": skip_tokens, "teacher_mode": teacher_mode,
            "train_limit": train_limit, "eval_limit": eval_limit, "seed": seed}
    _retry(lambda: wandb.init(project=wandb_project,
                              name=run_name or f"{arm}-{model_name.split('/')[-1]}",
                              config=conf, tags=[arm, "rounds"], reinit=True),
           "wandb.init")
    wandb.define_metric("rounds/round")
    wandb.define_metric("rounds/*", step_metric="rounds/round")
    wandb.define_metric("micro/step")
    wandb.define_metric("micro/*", step_metric="micro/step")

    # --- model setup -----------------------------------------------------------

    def fresh_model():
        m = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to("cuda")
        m.config.use_cache = False
        return m

    @torch.no_grad()
    def _gen_batch(model_obj, prompts, max_new):
        """On-policy rollout: pure sampling (temp 1.0, no truncation)."""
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
                for row_ in gen_rows[:, enc.input_ids.shape[1]:].tolist():
                    cont = []
                    for tkn in row_:
                        cont.append(tkn)
                        if tkn == eos:
                            break
                    outs.append(cont)
            return outs
        finally:
            tok.padding_side = prev

    def sft_dataset(rows_):
        return Dataset.from_list([
            {"prompt": render(student_messages(r)),
             "completion": json.dumps(r["target"]) + tok.eos_token}
            for r in rows_
        ])

    def train_args(cls, outdir, schedule):
        kw = dict(output_dir=outdir, num_train_epochs=epochs_per_round,
                  per_device_train_batch_size=batch, gradient_accumulation_steps=accum,
                  learning_rate=lr, logging_steps=1, bf16=True, max_grad_norm=1.0,
                  report_to="wandb", save_strategy="no", remove_unused_columns=False,
                  seed=seed)
        if schedule == "cosine":
            kw.update(lr_scheduler_type="cosine", warmup_ratio=0.1)
        else:
            kw.update(lr_scheduler_type="constant", warmup_ratio=0.0)
        if cls is SFTConfig:
            # grad-checkpointing for all SFT-style arms — a 24GB card OOMs on full
            # activations even for LoRA; the adapters arm wires
            # enable_input_require_grads() so gc works with a pre-built PeftModel.
            kw.update(max_length=MAX_LEN, gradient_checkpointing=True)
        return cls(**kw)

    # ============================ SFT arm =======================================
    if arm == "sft":
        model = fresh_model()
        snap(model, 0)
        for t in traits:
            print(f"\n=== SFT round {t.round}: {t.name} ===")
            trainer = SFTTrainer(model=model, args=train_args(SFTConfig, "/tmp/r", "constant"),
                                 train_dataset=sft_dataset(round_train[t.round]),
                                 processing_class=tok)
            trainer.train()
            del trainer
            torch.cuda.empty_cache()
            snap(model, t.round)

    # ============================ SDFT arm ======================================
    elif arm == "sdft":
        model = fresh_model()
        snap(model, 0)
        teacher = None

        class SDFTTrainer(Trainer):
            def compute_loss(self, mdl, inputs, return_outputs=False, **kw):
                batch_ = inputs["batch"]
                losses, clens = [], []
                prompts = [render(student_messages(ex)) for ex in batch_]
                conts = _gen_batch(mdl, prompts, max_new_tokens)
                items = [(tok(p, add_special_tokens=False).input_ids, c, ex)
                         for p, c, ex in zip(prompts, conts, batch_, strict=True) if c]
                s_l = [(response_logits(mdl, pid, c, MAX_LEN), c)
                       for pid, c, _ in items]
                with torch.no_grad():
                    t_pids = [tok(render(teacher_messages(ex)),
                                  add_special_tokens=False).input_ids
                              for _, _, ex in items]
                    t_l = [(response_logits(teacher, tp, c, MAX_LEN), c)
                           for tp, (_, c) in zip(t_pids, s_l, strict=True)]
                for (sl, c), (tl, _) in zip(s_l, t_l, strict=True):
                    if sl is None or tl is None:
                        continue
                    mask = torch.ones(1, len(c), device=sl.device)
                    if skip_tokens > 0:
                        mask[:, :skip_tokens] = 0.0
                    losses.append(analytic_token_kl(sl.unsqueeze(0), tl.unsqueeze(0),
                                                    mask, direction=kl_direction))
                    clens.append(len(c))
                loss = (torch.stack(losses).mean() if losses else
                        sum(p.sum() for p in mdl.parameters() if p.requires_grad) * 0.0)
                self._micro = getattr(self, "_micro", 0) + 1
                if wandb.run is not None:
                    wandb.log({"micro/kl": loss.item(),
                               "micro/cont_len": (sum(clens) / len(clens)) if clens else 0,
                               "micro/usable": len(losses) / max(len(batch_), 1),
                               "micro/step": self._micro})
                return loss

        class EmaCb(TrainerCallback):
            def on_step_end(self, args, state, control, model=None, **kw):
                for pt, ps in zip(teacher.parameters(), model.parameters(), strict=True):
                    pt.data.mul_(1 - sdft_ema).add_(ps.data.detach(), alpha=sdft_ema)

        def collate(f):
            return {"batch": f}

        for t in traits:
            print(f"\n=== SDFT round {t.round}: {t.name} ===")
            if teacher_mode == "copy" or teacher is None:
                del teacher
                torch.cuda.empty_cache()
                # the teacher must enter round r knowing rounds < r
                teacher = copy.deepcopy(model).eval().requires_grad_(False)
            trainer = SDFTTrainer(model=model,
                                  args=train_args(TrainingArguments, "/tmp/r", "cosine"),
                                  data_collator=collate,
                                  train_dataset=round_train[t.round],
                                  callbacks=[EmaCb()])
            trainer.train()
            del trainer
            torch.cuda.empty_cache()
            snap(model, t.round)

    # ============================ adapters arm ==================================
    else:
        base = fresh_model()
        model = None
        trained_adapters: list[str] = []
        merged: dict[tuple[str, str], str] = {}

        def route(ex) -> str | None:
            visible = sorted({tr for o in ex["scene_state"]["objects"]
                              for tr in o.get("traits", [])},
                             key=lambda tr: TRAITS[tr].round)
            visible = [tr for tr in visible if f"r{TRAITS[tr].round}" in trained_adapters]
            if visible:
                return f"r{TRAITS[visible[0]].round}"
            toks = {w for o in ex["scene_state"]["objects"] for w in o["id"].split("_")}
            for tr in TRAITS.values():
                if f"r{tr.round}" in trained_adapters and \
                        toks & {w for oid in tr.objects for w in oid.split("_")}:
                    return f"r{tr.round}"
            return None

        def mmlu_disable_adapter():
            with model.disable_adapter():
                return mmlu_accuracy(model, tok, mmlu_items)

        def grouped_eval(rows_):
            groups: dict[str | None, list] = {}
            route_counts = {"oracle": 0, "lexical": 0, "base": 0}
            for ex in rows_:
                r = route(ex)
                has_visible = any(o.get("traits") for o in ex["scene_state"]["objects"])
                route_counts["oracle" if (r and has_visible) else
                             "lexical" if r else "base"] += 1
                groups.setdefault(r, []).append(ex)
            out: dict = {}
            stages: dict[str, int] = {}
            for aname, exs in groups.items():
                if aname is None:
                    with model.disable_adapter():
                        res = eval_rows(model, exs)
                else:
                    model.set_adapter(aname)
                    res = eval_rows(model, exs)
                for k, v in res.pop("_stages", {}).items():
                    stages[k] = stages.get(k, 0) + v
                for fam, acc in res.items():
                    # average across groups that share a family (weighted by count)
                    prev_n, prev = out.get(fam, (0, 0.0))
                    n = sum(1 for e in exs if e["task_family"] == fam)
                    out[fam] = (prev_n + n, (prev * prev_n + acc * n) / (prev_n + n))
            flat = {fam: acc for fam, (n, acc) in out.items()}
            flat["_stages"] = stages
            if wandb.run is not None:
                total = max(sum(route_counts.values()), 1)
                wandb.log({f"rounds/route_{k}_frac": v / total
                           for k, v in route_counts.items()})
            return flat

        def comp_variant_eval(after_round):
            """Extra composition report: adapter-A vs adapter-B vs linear merge."""
            for (a, b), rows_ in comp_rows.items():
                ra, rb = f"r{TRAITS[a].round}", f"r{TRAITS[b].round}"
                if ra not in trained_adapters or rb not in trained_adapters:
                    continue
                scores = {}
                for tag, aname in [("A", ra), ("B", rb)]:
                    model.set_adapter(aname)
                    res = eval_rows(model, rows_)
                    res.pop("_stages", None)
                    scores[tag] = next(iter(res.values()), 0.0)
                if (a, b) not in merged:
                    mname = f"merge_{ra}_{rb}"
                    model.add_weighted_adapter([ra, rb], [1.0, 1.0], mname,
                                               combination_type="linear")
                    merged[(a, b)] = mname
                model.set_adapter(merged[(a, b)])
                res = eval_rows(model, rows_)
                res.pop("_stages", None)
                scores["merged"] = next(iter(res.values()), 0.0)
                print(f"[adapters] comp {a}+{b}: {scores}")
                if wandb.run is not None:
                    wandb.log({f"rounds/comp_{a}_{b}_{k}": v for k, v in scores.items()}
                              | {"rounds/round": after_round})

        for t in traits:
            print(f"\n=== adapters round {t.round}: {t.name} ===")
            aname = f"r{t.round}"
            if model is None:
                model = get_peft_model(base, lora_config(cfg), adapter_name=aname)
                model.enable_input_require_grads()  # gc + pre-built PeftModel
                snap(model, 0, route_fn=route, extra_eval=grouped_eval)  # base row
            else:
                model.add_adapter(aname, lora_config(cfg))
            for name, p in model.named_parameters():
                if "lora_" in name:
                    p.requires_grad_(f".{aname}." in name)
            model.set_adapter(aname)
            trainer = SFTTrainer(model=model, args=train_args(SFTConfig, "/tmp/r", "cosine"),
                                 train_dataset=sft_dataset(round_train[t.round]),
                                 processing_class=tok)
            trainer.train()
            del trainer
            torch.cuda.empty_cache()
            trained_adapters.append(aname)
            snap(model, t.round, route_fn=route, extra_eval=grouped_eval)
            if comp_variants == "all":
                comp_variant_eval(t.round)

    # --- final CL metrics -------------------------------------------------------

    metrics = cl_metrics(matrix)
    print(f"\n=== CL METRICS ({arm}) ===")
    for k in ("acc_final", "aia_auc", "bwt", "fwt", "forgetting"):
        print(f"  {k:>10}: {metrics[k]:+.4f}")
    print(f"  acquisition: {['%.2f' % a for a in metrics['acquisition']]}")
    results_file.write_text(json.dumps(
        {"arm": arm, "model": model_name, "config": conf, "snaps": snaps,
         "matrix": matrix, "cl_metrics": {k: v for k, v in metrics.items()
                                          if k != "matrix"}}, indent=2))
    print(f"results -> {results_file}")
    wandb.finish()
    return metrics


@app.local_entrypoint()
def main(arm: str = "sdft", model_name: str = "Qwen/Qwen3-4B", rounds_n: int = 5,
         epochs_per_round: int = 0, batch: int = 0, accum: int = 0, lr: float = 0.0,
         sdft_ema: float = 0.01, kl_direction: str = "forward", skip_tokens: int = 0,
         teacher_mode: str = "copy", mmlu_n: int = 200, base_eval_n: int = 64,
         eval_limit: int = 0, train_limit: int = 0, battery: str = "auto",
         comp_variants: str = "all", max_new_tokens: int = 384, seed: int = 0,
         out_dir: str = "out", wandb_project: str = "qwench-rounds", run_name: str = ""):
    print(rounds.remote(arm, model_name, rounds_n, epochs_per_round, batch, accum, lr,
                        sdft_ema, kl_direction, skip_tokens, teacher_mode, mmlu_n,
                        base_eval_n, eval_limit, train_limit, battery, comp_variants,
                        max_new_tokens, seed, out_dir, wandb_project, run_name))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["sft", "sdft", "adapters"])
    ap.add_argument("--model_name", default="Qwen/Qwen3-4B")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--epochs_per_round", type=int, default=0)  # 0 = per-arm default
    ap.add_argument("--batch", type=int, default=0)
    ap.add_argument("--accum", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.0)
    ap.add_argument("--sdft_ema", type=float, default=0.01)
    ap.add_argument("--kl_direction", default="forward", choices=["forward", "reverse"])
    ap.add_argument("--skip_tokens", type=int, default=0)
    ap.add_argument("--teacher_mode", default="copy", choices=["copy", "persist"])
    ap.add_argument("--mmlu_n", type=int, default=200)
    ap.add_argument("--base_eval_n", type=int, default=64)
    ap.add_argument("--eval_limit", type=int, default=0)
    ap.add_argument("--train_limit", type=int, default=0)
    ap.add_argument("--battery", default="auto", choices=["auto", "full"])
    ap.add_argument("--comp_variants", default="all", choices=["single", "all"])
    ap.add_argument("--max_new_tokens", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--wandb_project", default="qwench-rounds")
    ap.add_argument("--run_name", default="")
    a = ap.parse_args()
    rounds.local(a.arm, a.model_name, a.rounds, a.epochs_per_round, a.batch, a.accum,
                 a.lr, a.sdft_ema, a.kl_direction, a.skip_tokens, a.teacher_mode,
                 a.mmlu_n, a.base_eval_n, a.eval_limit, a.train_limit, a.battery,
                 a.comp_variants, a.max_new_tokens, a.seed, a.out_dir,
                 a.wandb_project, a.run_name)
