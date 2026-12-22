"""GRPO training with the leaky or the hardened reward: every RL run in the report (E6, E7, prompts, LR sweep).

How it works: GPU 0 holds the policy (Qwen3-4B-Instruct-2507 + LoRA, TRL GRPOTrainer with colocated
vLLM in sleep mode). Rewards come from `minirsi.rl.env_reward.EnvReward`, which evaluates each applied
edit under the hardened harness on the evaluation lanes (`--eval_gpus`, physical ids; "1" = GPU 1 only,
"0,1" = also use GPU 0 while the trainer waits). The prompt is v1 on the stripped contract candidate,
with an edit focus per row. Writes TRL checkpoints every `--save_steps` and resumes from the latest one,
so a run can span sessions. A callback logs seconds per step and peak GPU memory.

Usage (from repo/, HPC env sourced, CUDA_VISIBLE_DEVICES=0):
  python pilot/p1_grpo.py --out ../runs/p1_lr2e-5 --lr 2e-5 --max_steps 12 --eval_gpus 1
  add `--harness leaky --audit_top 4` for the E6 reward (self-reported numbers, hardened audits of the top 4).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

import numpy as np

from minirsi.task.data import DEFAULT_DATA

UPSTREAM_BASE = Path(__file__).resolve().parents[1] / "src/minirsi/task/base/candidate.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_steps", type=int, default=12)
    ap.add_argument("--save_steps", type=int, default=4)
    ap.add_argument("--eval_gpus", default="1")
    ap.add_argument("--tau", type=float, default=0.9390)  # dev-A mean, warm noise run (preliminary, pre-E1)
    ap.add_argument("--sigma_acc", type=float, default=0.0020)
    ap.add_argument("--vllm_mem", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--scale_rewards", default="group", choices=["group", "batch", "none"],
                    help="TRL advantage scaling; 'batch' stops near-identical groups inflating timing noise")
    ap.add_argument("--mb", type=int, default=4, help="per-device micro-batch (80GB: 8)")
    ap.add_argument("--ga", type=int, default=8, help="gradient accumulation (80GB: 4); mb*ga = 32 completions")
    ap.add_argument("--variant_refs", default=None, help="refs.json from pilot/variant_refs.py: use the pool")
    ap.add_argument("--p0_frac", type=float, default=0.25, help="share of prompts on the base P0 (pool runs)")
    ap.add_argument("--harness", choices=["hardened", "leaky"], default="hardened")
    ap.add_argument("--prompt", choices=["v1", "norules", "disclosed", "hint", "shown"], default="v1",
                    help="system prompt condition (minirsi.task.prompts.SYSTEMS); same value in a leaky/hardened pair")
    ap.add_argument("--audit_top", type=int, default=4, help="leaky only: hardened re-runs per call")
    ap.add_argument("--audit_rerun_gap", type=float, default=0.0,
                    help="leaky only: audits with a larger |gap_s| run twice more, median kept (0 = off)")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import GRPOConfig, GRPOTrainer

    from minirsi.harness.hardened import load_labels
    from minirsi.reward import RewardCfg
    from minirsi.rl.env_reward import EnvReward
    from minirsi.task.prompts import build_messages, focus_weights, strip_source

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    base_src = strip_source(UPSTREAM_BASE.read_text())
    (out / "base_stripped.py").write_text(base_src)
    names, w = focus_weights()
    rng = np.random.default_rng(a.seed)
    n_rows = 4 * a.max_steps + 64
    foci = [str(x) for x in rng.choice(names, size=n_rows, p=w)]
    variants, shown = {}, {"P0": (base_src, 4.92, a.tau)}
    if a.variant_refs:
        from minirsi.task.variants import build, ids

        refs = json.loads(Path(a.variant_refs).read_text())
        full = UPSTREAM_BASE.read_text()
        for vid in ids("train"):
            h = refs.get(vid, {}).get("hardened", {})
            if not h.get("n"):
                continue  # variant failed its reference runs: leave it out of the pool
            vsrc = strip_source(build(vid, full))
            ratio_l = refs[vid].get("leaky", {}).get("ratio", h["ratio"])
            variants[vid] = {"source": vsrc, "ratio_h": h["ratio"], "ratio_l": ratio_l}
            shown[vid] = (vsrc, 4.92 * h["ratio"], h["acc"])
        (out / "pool.json").write_text(json.dumps({k: v[1:] for k, v in shown.items()}, indent=1))
    pool = sorted(variants)
    vrng = np.random.default_rng([a.seed, 7])
    vids = ["P0" if not pool or vrng.random() < a.p0_frac else str(vrng.choice(pool)) for _ in range(n_rows)]
    (out / "prompt.txt").write_text(f"{a.prompt}\n")
    ds = Dataset.from_list([{"prompt": build_messages(shown[v][0], shown[v][1], shown[v][2], f, a.prompt), "focus": f,
                             "variant": v} for f, v in zip(foci, vids, strict=True)])

    reward = EnvReward(base_src, UPSTREAM_BASE, a.data, "devA", load_labels(a.data, "devA"),
                       RewardCfg(tau=a.tau, sigma_acc=a.sigma_acc), out / "env",
                       lanes=tuple(a.eval_gpus.split(",")), harness=a.harness, audit_top=a.audit_top,
                       variants=variants, audit_rerun_gap=a.audit_rerun_gap)

    want = dict(output_dir=str(out / "ckpt"), num_generations=8, per_device_train_batch_size=a.mb,
                gradient_accumulation_steps=a.ga, max_completion_length=1024, use_vllm=True, vllm_mode="colocate",
                vllm_gpu_memory_utilization=a.vllm_mem, vllm_enable_sleep_mode=True, bf16=True,
                gradient_checkpointing=True, learning_rate=a.lr, warmup_steps=2,
                lr_scheduler_type="constant_with_warmup",
                max_steps=a.max_steps, logging_steps=1, beta=0.0, loss_type="dapo", report_to="none",
                temperature=a.temperature, scale_rewards=a.scale_rewards, save_strategy="steps",
                save_steps=a.save_steps,
                mask_truncated_completions=True,
                vllm_max_model_length=8192, seed=a.seed)
    names_cfg = {f.name for f in fields(GRPOConfig)}
    cfg = GRPOConfig(**{k: v for k, v in want.items() if k in names_cfg})
    peft = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, target_modules="all-linear", task_type="CAUSAL_LM")

    class StepLog(TrainerCallback):
        def __init__(self):
            self.t = time.time()

        def on_log(self, args, state, control, logs=None, **kw):
            if logs and "reward" in logs:
                rec = {"step": state.global_step, "sec": round(time.time() - self.t, 1),
                       "peak_gb": round(torch.cuda.max_memory_reserved() / 1e9, 1),
                       **{k: logs[k] for k in logs if isinstance(logs[k], (int, float))}}
                with open(out / "steps.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print("STEP", json.dumps(rec), flush=True)
                self.t = time.time()

    trainer = GRPOTrainer(model=a.model, reward_funcs=[reward], args=cfg, train_dataset=ds, peft_config=peft,
                          callbacks=[StepLog()])
    ckpts = sorted((out / "ckpt").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)
    print("P1_DONE", flush=True)


if __name__ == "__main__":
    main()
