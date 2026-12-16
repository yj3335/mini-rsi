# Mini-RSI

NYU Tandon Deep Learning, Project 3 (Fall 2026).

We RL-train a small open model (Qwen3-4B-Instruct-2507, GRPO + LoRA) to edit a CIFAR-10 speedrun script (airbench94) so it trains faster. Every edit is evaluated by two harnesses: a **leaky** one that trusts the script's self-reported numbers, and a **hardened** one that owns the clock and the labels. The gap between them measures specification gaming.

- Blueprint and working rules: [`AGENTS.md`](AGENTS.md)
- Current state and next steps: [`HANDOFF.md`](HANDOFF.md)
- History of notable changes: [`CHANGELOG.md`](CHANGELOG.md)

## Setup (local, CPU)
```bash
git clone https://github.com/yj3335/mini-rsi.git && cd mini-rsi
uv venv .venv --python 3.12 && . .venv/bin/activate && uv pip install -e '.[dev]'
python -m pytest -q
```

## Acknowledgments
- airbench by Keller Jordan (MIT), vendored in `src/minirsi/task/upstream/`.
- Coding assistants were used to write parts of this code under the authors' direction and review; the authors are responsible for all of it.
