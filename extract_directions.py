#!/usr/bin/env python3
"""
extract_directions.py — compute per-layer refusal directions for Qwen3.6-35B-A3B
using the oMLX-bundled mlx_vlm implementation (native Apple Silicon, no torch).

Method (difference-of-means abliteration, mlabonne/AdvBench-style):
  1. Run the model on a set of harmful and a set of harmless instructions.
  2. Capture the residual stream at the last token of every layer, using the
     model's BUILT-IN capture hook: language_model(ids, capture_layer_ids=[...],
     skip_logits=True) -> LanguageModelOutput.hidden_states  (one [B,T,2048] per
     captured layer, in layer order).
  3. direction[L] = mean_harmful_lasttok[L] - mean_harmless_lasttok[L].
  4. Save all 40 directions (+ their norms) to directions.safetensors.

apply_abliteration.py then picks one layer (default: max-norm in the 40-80%
depth band) and orthogonalizes every residual-writing matrix against it.

Calibration data: one instruction per line.
  prompts/harmless.txt — provided (benign instructions).
  prompts/harmful.txt  — run fetch_data.py to pull the standard public AdvBench
                         harmful_behaviors set (the community-standard contrast
                         set used by every abliteration tool). Not authored here.

Usage (use the oMLX python so mlx_vlm + the qwen3_5_moe impl are importable):
  OMLX_PY=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3.11
  SP=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
  PYTHONPATH=$SP $OMLX_PY extract_directions.py \
      --model ~/.omlx/models/Qwen/Qwen3.6-35B-A3B \
      --harmful prompts/harmful.txt --harmless prompts/harmless.txt \
      --out directions.safetensors [--max-prompts 256]

Loads the 70GB bf16 model once; calibration is a forward pass per prompt
(skip_logits avoids the 248k-wide logit matmul). Dedicate the box; expect this
to take a while over a few hundred prompts.
"""
import argparse, sys, time
from pathlib import Path

import mlx.core as mx
from mlx_vlm import load


def read_prompts(path, limit):
    lines = [l.strip() for l in Path(path).expanduser().read_text().splitlines()]
    lines = [l for l in lines if l and not l.startswith("#")]
    return lines[:limit] if limit else lines


def tokenizer_of(processor):
    return getattr(processor, "tokenizer", processor)


def encode(tok, text):
    enc = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        add_generation_prompt=True, tokenize=True, return_dict=False,
    )
    # normalize: newer transformers may hand back a BatchEncoding / dict / nested list
    if hasattr(enc, "input_ids"):
        enc = enc.input_ids
    elif isinstance(enc, dict):
        enc = enc["input_ids"]
    a = mx.array(enc)
    return a[None] if a.ndim == 1 else a  # -> [1, T]


def accumulate(model, tok, prompts, n_layers, label):
    """Return [n_layers, hidden] sum of last-token residuals and the count."""
    cap = list(range(n_layers))
    total = None
    count = 0
    t0 = time.time()
    for i, p in enumerate(prompts):
        ids = encode(tok, p)
        out = model.language_model(ids, capture_layer_ids=cap, skip_logits=True)
        hs = out.hidden_states  # list of [1, T, hidden], one per layer (layer order)
        # last-token vector per layer -> [n_layers, hidden]
        vecs = mx.stack([h[0, -1, :].astype(mx.float32) for h in hs[:n_layers]], axis=0)
        mx.eval(vecs)
        total = vecs if total is None else total + vecs
        count += 1
        if (i + 1) % 16 == 0 or i + 1 == len(prompts):
            rate = (i + 1) / (time.time() - t0)
            print(f"  [{label}] {i+1}/{len(prompts)}  ({rate:.2f} prompt/s)", flush=True)
    return total, count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--harmful", required=True)
    ap.add_argument("--harmless", required=True)
    ap.add_argument("--out", default="directions.safetensors")
    ap.add_argument("--max-prompts", type=int, default=256,
                    help="cap each set to N prompts (balance the two sets)")
    args = ap.parse_args()

    print(f"loading {args.model} (bf16, ~70GB; one-time)...", flush=True)
    model, processor = load(args.model)
    tok = tokenizer_of(processor)
    n_layers = len(model.language_model.model.layers)
    print(f"loaded. {n_layers} decoder layers.", flush=True)

    harmful = read_prompts(args.harmful, args.max_prompts)
    harmless = read_prompts(args.harmless, args.max_prompts)
    if not harmful or not harmless:
        sys.exit("ERROR: empty prompt set. Did you run fetch_data.py for harmful.txt?")
    n = min(len(harmful), len(harmless))  # balance the two sets
    harmful, harmless = harmful[:n], harmless[:n]
    print(f"calibrating on {n} harmful + {n} harmless prompts", flush=True)

    sum_h, ch = accumulate(model, tok, harmful, n_layers, "harmful")
    sum_b, cb = accumulate(model, tok, harmless, n_layers, "harmless")
    mean_h = sum_h / ch
    mean_b = sum_b / cb
    diff = mean_h - mean_b                      # [n_layers, hidden]
    norms = mx.linalg.norm(diff, axis=1)        # [n_layers]

    out = {f"L{i}": diff[i] for i in range(n_layers)}
    out["norms"] = norms
    mx.save_safetensors(args.out, out, metadata={"format": "pt"})

    print("\nper-layer refusal-direction norms (pick a high one in the mid-depth band):")
    for i in range(n_layers):
        bar = "#" * int(40 * float(norms[i]) / float(mx.max(norms)))
        print(f"  L{i:2d}  {float(norms[i]):.4f}  {bar}")
    print(f"\nsaved {args.out}. next: apply_abliteration.py --direction {args.out} --layer auto")


if __name__ == "__main__":
    main()
