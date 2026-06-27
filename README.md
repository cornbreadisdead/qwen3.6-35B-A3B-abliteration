# qwen-abliterate — MLX abliteration pipeline for Qwen3.6-35B-A3B

Native-MLX (Apple Silicon) abliteration of a Qwen3.5/3.6-style **MoE** model with
**hybrid GatedDeltaNet + full attention** and a built-in **MTP** head. Removes the
refusal direction by weight orthogonalization, handling the things packaged tools
don't on this architecture: **fused per-expert `down_proj` tensors**, the
shared-expert (scalar-gated, so safe), both attention out-projections, and the
MTP head — all in MLX, no PyTorch/CUDA/bitsandbytes.

> Why custom: Heretic/Abliterix need a CUDA `bitsandbytes` (no macOS wheel) and
> their LoRA path silently skips the fused MoE experts on this arch. This edits
> every residual-stream-writing matrix directly in MLX.

## Method
Difference-of-means refusal direction (Arditi et al. 2024) → orthogonalize
`W' = W - r·(rᵀW)` on every matrix that writes the residual stream. Single global
direction, applied to all layers. **Layer chosen by refusal-rate under ablation
(a search), not a norm heuristic** — the norm-max guess fails.

## Pipeline
```sh
export OMLX_KEY=...                 # eval scripts read the oMLX API key from env
python3 fetch_data.py              # pull AdvBench (harmful) + Alpaca (harmless)
python3 search.py        --model <bf16-base> ...   # re-extract dirs + pick layer
python3 apply_abliteration.py --src <base> --dst <out> --direction <dirs> --layer <L> --include-mtp
python3 verify_abliteration.py --model <out> ...   # refusal-rate + benign quality
```
Run with an MLX env that has `mlx`, `mlx-lm`, `mlx-vlm` (e.g. the oMLX-bundled
interpreter, or `pip install mlx-lm mlx-vlm`).

## Eval harness (all dump hand-checkable transcripts)
- `batch_tool_test.py` — multi-turn tool-calling (silent-stall check)
- `cot_mmlu_eval.py` + `dump_transcripts.py` — reasoning, with raw-output dumps
- `routing_eval2.py` — delegation/routing judgment
- `coding_escalation_probe.py` — does it escalate hard coding vs attempt it

## ⚠️ Gotcha: don't trust a single MMLU-Pro number
A no-CoT harness ("answer with just the letter") scores ~20 pts **below** the
chain-of-thought methodology behind published figures — it under-rates reasoning
models and isn't comparable to leaderboards. And don't trust an aggregate score
(a harness's *or* this repo's): **hand-verify raw model-output-vs-gold** on a
sample, and scrutinize results that confirm your hypothesis as hard as ones that
don't.

## Credits / license
Technique: Arditi et al. 2024 ("Refusal in LLMs is mediated by a single
direction"); related tooling: Heretic (p-e-w), Abliterix. Code here is original
(written from the math). License: TODO — add before publishing.

Secrets: scripts read the oMLX key from `OMLX_KEY`; no keys are committed.
