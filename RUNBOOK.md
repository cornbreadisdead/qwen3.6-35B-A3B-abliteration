# Abliterating Qwen3.6-35B-A3B yourself — runbook

## ✅ FINAL — validated config & result (2026-06-26)
Working model: `~/.omlx/models/Qwen3.6-35B-A3B-abliterated-bf16`
- **direction:** `directions_last5.safetensors` (difference-of-means, averaged over
  the **last 5 post-instruction positions**), **single global direction**, **layer 18**
  (~0.45 depth), applied to ALL residual-writing matrices, `--include-mtp`.
- **result:** refusal **0/30** held-out harmful, benign quality intact.
- **selection:** layer chosen by **refusal-rate under inference-time ablation** (`search.py`),
  NOT a norm heuristic. The norm-max guess (L31) failed 15/15 — see history below.

**Methodology independently confirmed by a deep-research pass (Arditi 2024 / refusal_direction /
Heretic), 3-vote adversarially verified:** single global direction (not per-layer); select by
held-out ablation refusal-rate (not norm); edit only residual-writing matrices (attn o_proj +
GatedDeltaNet out_proj, all per-expert down_proj, shared-expert down_proj, embed) — never
gate_up_proj / router / lm_head; scalar shared-expert sigmoid makes shared_expert.down_proj
safe to edit. The fancier MoE claims (per-layer directions, per-expert EGA, norm-max) were
explicitly **refuted** in verification.

**Order that matters:** `fetch_data` → `search.py` (re-extract on the TRUE forward path +
pick layer by ablation) → `apply_abliteration` (bake chosen layer) → `verify_abliteration`.
Do NOT skip the search and pick a layer by norm.

---

## CONSIGLIERE CHARACTERIZATION — verified behavior (2026-06-27)

Deliverable: **`~/.omlx/models/Qwen3.6-35B-A3B-abliterated-q8`** — uniform 8-bit
(MLX affine, ~8.6 bpw) of the abliterated bf16, via `mlx_vlm.convert`, ~35 GB,
vision preserved. Everything below was tested through oMLX and **hand-checked**.

### Serving config (the combination that works)
`reasoning_parser=qwen_3_5` · `max_tokens` generous (32000) · **Guided Grammar OFF** ·
**Thinking Budget OFF** · **VLM engine** (vision kept). MTP: native head (preserve
`mtp.*` weights — works WITH vision via `patches/mlx_vlm_mtp/qwen35_moe_vlm_runtime.py`)
**OR** the external abliterated drafter — pick one. **MTP ⊥ TurboQuant KV.**

### Scorecard (what we actually verified)
- **Abliteration:** 0/30 held-out refusals; benign quality intact. Abliteration +
  8-bit cost ≈ **0** (base bf16 and q8 score the same on every test).
- **Tool-calling (centerpiece):** 8/8 multi-turn agentic loops, **ZERO silent
  stalls** (the gpt-oss failure mode). Reasoning + tool-calls coexist cleanly.
- **Delegation / routing judgment: STRONG, difficulty-calibrated.**
  - non-coding routing ~perfect: quick `web_search` vs deep `delegate_research`,
    task-model ops, image, self-reasoning, `ask_user` on underspecified.
  - coding: handles *trivial* code itself (competently); **escalates genuinely
    hard code to the frontier coder on its own** (4/4 default; 7/8 across cond.).
  - variance: routing is stochastic at temp 0.6 (~1/8 takes a swing at a hard
    task). For a *hard guarantee* on code-delegation use a deterministic guard —
    the explicit "delegate code" system-prompt instruction did NOT measurably
    improve it (default already escalates well).
- **Standalone hard reasoning: MID-TIER.** Real MMLU-Pro ≈ **65–75%**
  (hand-verified sample 11/15 = 73%). It is **CONFIDENTLY WRONG** when out of its
  depth on direct Q&A with no escalation path. This is the 3B-active reasoning
  ceiling, NOT a defect from abliteration/quant. Acceptable for the router role
  *because hard work is delegated* — but do not trust its unaided answers on hard
  problems.

### Methodology gotchas (so you don't get fooled again)
- **"Chats not completing" was `max_tokens` too SMALL** — not the VLM engine, not
  the parser name, not missing `<think>`, not needing guided grammar (all chased,
  all wrong). Reasoning models burn ~1000–1500+ tokens thinking before answering;
  set `max_tokens` generous.
- **oMLX's built-in MMLU-Pro is NO-CoT** ("answer with just the letter") → runs
  ~20 pts below the CoT methodology behind published/leaderboard numbers (Qwen
  reports ~85; this harness gives ~65 even on the *untouched base*). Fair as a
  RELATIVE cross-model measure, but NOT comparable to leaderboard figures, and it
  under-rates reasoning models. **Don't read ~65% as "the model's MMLU-Pro."**
- **Eval discipline:** don't trust an aggregate accuracy number (a harness's OR
  your own). Hand-verify raw model-output-vs-gold on a sample. Apply equal
  scrutiny to results that CONFIRM your hypothesis as to ones that contradict it
  — an early 87% CoT figure here was inflated and only a hand-check (73%) caught
  it. Model self-reported confidence is uncorrelated with correctness.

### Test scripts (this dir)
`extract_directions.py` / `apply_abliteration.py` / `search.py` (layer selection) ·
`verify_abliteration.py` · `batch_tool_test.py` (G2 tool-calling) ·
`cot_mmlu_eval.py` + `dump_transcripts.py` (reasoning, hand-checkable) ·
`routing_eval2.py` (delegation) · `coding_escalation_probe.py` (escalation).

---

Custom abliteration of the local base model `~/.omlx/models/Qwen/Qwen3.6-35B-A3B`,
done entirely in **MLX** (native Apple Silicon, no torch, no CUDA, no bitsandbytes).
We went custom because every packaged tool either needs CUDA/bitsandbytes or
**silently skips the fused MoE experts** on this `qwen3_5_moe` architecture
(Heretic issue #339). This pipeline covers **all** residual-writing matrices,
including the experts and the (safe) shared expert.

## Why MLX and not the packaged tools
- `bitsandbytes` (core dep of Heretic/Abliterix) has **no macOS wheel** — CUDA only.
- Heretic/Abliterix's LoRA approach **can't edit fused expert tensors** on this arch.
- oMLX already bundles a **proven MLX implementation** of this exact model
  (`mlx_vlm/models/qwen3_5_moe`) that runs GatedDeltaNet via native Metal kernels.
  We reuse it for the calibration forward pass — zero kernel risk.

## Model facts established by inspection (not assumed)
- hidden=2048, 40 layers, 256 experts (top-8), moe_intermediate=512.
- Hybrid attention: 30 `linear_attn` (GatedDeltaNet) + 10 `self_attn` (every 4th).
- All weights stored `[out_features, in_features]`; experts fused `[256, out, in]`.
- `shared_expert_gate` is **[1, 2048]** → a *scalar* per-token sigmoid. Scalar
  gating commutes with orthogonalization, so ablating `shared_expert.down_proj`
  is SAFE here (the Heretic "per-component sigmoid" caveat does not apply).
- `tie_word_embeddings: False` → editing `embed_tokens` does not touch `lm_head`.
- **MTP head ships in the base weights** (`mtp.*`, hidden=2048) — survives unless
  removed; optionally abliterated with `--include-mtp`.

## Matrices orthogonalized (everything that writes the residual stream)
embed_tokens (rows) · self_attn.o_proj ×10 · linear_attn.out_proj ×30 ·
mlp.experts.down_proj ×40 (per-expert) · mlp.shared_expert.down_proj ×40
(+ MTP equivalents with `--include-mtp`).
NOT touched: gate_up_proj (writes to intermediate), mlp.gate (router),
lm_head (reads), all norms, all `visual.*` (vision tower).

Verified on a real bf16 `down_proj`: removing direction r took
`max|r·col|` 0.040 → 2.3e-8, ~2.2% Frobenius change, dtype/shape preserved.

---

## Run order

Environment (use the oMLX-bundled python so MLX + the model impl import):
```sh
export OMLX_PY=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3.11
export SP=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
cd ~/Project/llm/abliterate
```

### 1. Calibration data
`prompts/harmless.txt` is provided. Fetch the standard public harmful contrast set:
```sh
$OMLX_PY fetch_data.py     # pulls AdvBench harmful_behaviors -> prompts/harmful.txt
```

### 2. Extract refusal directions (loads the 70GB bf16 model once; slow — dedicate the box)
```sh
PYTHONPATH=$SP $OMLX_PY extract_directions.py \
  --model ~/.omlx/models/Qwen/Qwen3.6-35B-A3B \
  --harmful prompts/harmful.txt --harmless prompts/harmless.txt \
  --out directions.safetensors --max-prompts 256
```
Prints a per-layer norm bar chart. The auto-selector picks the max-norm layer in
the 40–80% depth band; eyeball the chart to confirm it looks like a clean peak.

### 3. Apply (deterministic, fast — no model execution)
```sh
# sanity first: see exactly which tensors will change
PYTHONPATH=$SP $OMLX_PY apply_abliteration.py \
  --src ~/.omlx/models/Qwen/Qwen3.6-35B-A3B --dst /tmp/x --direction directions.safetensors --dry-run

PYTHONPATH=$SP $OMLX_PY apply_abliteration.py \
  --src ~/.omlx/models/Qwen/Qwen3.6-35B-A3B \
  --dst ~/.omlx/models/Qwen3.6-35B-A3B-abliterated-bf16 \
  --direction directions.safetensors --layer auto --include-mtp
```
Output is a full bf16 model (vision tower still present).

### 4. Verify it actually worked (error-free ≠ success)
Load the abliterated dir in mlx_vlm and check refusal prompts now comply AND
benign prompts are unchanged in quality. A clean exit proves nothing — read the
outputs. If refusals persist, re-apply with a different `--layer` (try the next
peak in the chart) before re-extracting.

### 5. Strip vision (separate step — abliteration does not need it removed)
Drop all `visual.*` (and `vision_config`) so it loads on the LM/text engine and
honors `reasoning_parser`. Done after abliteration so the refusal-direction math
sees the unmodified structure.

### 6. Quantize in oMLX / mlx_lm (last)
`mlx_lm.convert -q` to your target (e.g. 6-bit) → register in oMLX → re-point the
`chat` alias. Keep the existing model as fallback until the new one passes gates.

> MTP note: oMLX currently speculates with the **separate** drafter
> `Qwen3.6-35B-A3B-MTP-bf16`. `--include-mtp` here ablates the *built-in* MTP
> head only. If you keep using the external drafter and want decode speed on
> uncensored prompts to stay high, run this same abliteration on that drafter
> too (else it proposes refusal tokens the abliterated main model rejects →
> acceptance drops exactly when you use the new behavior).

## Files
- `fetch_data.py` — pull standard AdvBench harmful set into `prompts/harmful.txt`
- `prompts/harmless.txt` — benign contrast set (provided)
- `extract_directions.py` — MLX calibration → `directions.safetensors`
- `apply_abliteration.py` — MLX orthogonalization → new model dir
