#!/usr/bin/env python3
"""
apply_abliteration.py — orthogonalize Qwen3.6-35B-A3B residual-writing weights
against a refusal direction, fully in MLX (Apple Silicon native, no torch/CUDA).

This is the deterministic half of the pipeline. It does NOT run the model; it
edits weight tensors in place across the original safetensors shards and writes
a new model directory. Validated against the real bf16 weights:
  removing direction r from a down_proj expert took max|r·col| 0.040 -> 2.3e-8,
  ~2.2% Frobenius change, dtype/shape preserved.

What gets orthogonalized (every matrix that WRITES to the 2048-dim residual):
  - model.language_model.embed_tokens.weight            [vocab, 2048]  (rows)
  - layers.N.self_attn.o_proj.weight        (10 full-attn) [2048, 4096] (cols)
  - layers.N.linear_attn.out_proj.weight   (30 linear-attn)[2048, 4096] (cols)
  - layers.N.mlp.experts.down_proj         (40, fused 256) [256,2048,512](per-expert)
  - layers.N.mlp.shared_expert.down_proj.weight   (40)     [2048, 512]  (cols)
  - mtp.* equivalents                       (optional, --include-mtp)

NOT touched: gate_up_proj (writes to intermediate, not residual), mlp.gate
(router), lm_head (reads residual), all norms, all visual.* (vision tower —
stripped in a separate later step). shared_expert is SAFE to ablate here because
this model's shared_expert_gate is [1, 2048] => a scalar per-token sigmoid, which
commutes with orthogonalization (verified from config + mlx_vlm source).

Usage:
  python3 apply_abliteration.py \
      --src   ~/.omlx/models/Qwen/Qwen3.6-35B-A3B \
      --dst   ~/.omlx/models/Qwen3.6-35B-A3B-abliterated-bf16 \
      --direction directions.safetensors --layer auto
      [--include-mtp] [--dry-run]

Run with the oMLX-bundled python so MLX is importable:
  OMLX_PY=/Applications/oMLX.app/Contents/Resources/Python/cpython-3.11/bin/python3.11
  SP=/Applications/oMLX.app/Contents/Resources/Python/framework-mlx-base/lib/python3.11/site-packages
  PYTHONPATH=$SP $OMLX_PY apply_abliteration.py ...
"""
import argparse, json, os, re, shutil, struct, sys
from pathlib import Path

import mlx.core as mx

# ---- key targeting (orientation: all weights are [out_features, in_features]) ----
HIDDEN = 2048
EMBED_KEY = "model.language_model.embed_tokens.weight"
COL_PATTERNS = [   # 2D, hidden on axis 0 -> W' = (I - r r^T) W
    r"^model\.language_model\.layers\.\d+\.self_attn\.o_proj\.weight$",
    r"^model\.language_model\.layers\.\d+\.linear_attn\.out_proj\.weight$",
    r"^model\.language_model\.layers\.\d+\.mlp\.shared_expert\.down_proj\.weight$",
]
EXPERT_PATTERNS = [  # 3D [E, hidden, interm], hidden on axis 1 -> per-expert
    r"^model\.language_model\.layers\.\d+\.mlp\.experts\.down_proj$",
]
MTP_COL_PATTERNS = [
    r"^mtp\.layers\.\d+\.self_attn\.o_proj\.weight$",
    r"^mtp\.layers\.\d+\.mlp\.shared_expert\.down_proj\.weight$",
]
MTP_EXPERT_PATTERNS = [r"^mtp\.layers\.\d+\.mlp\.experts\.down_proj$"]

# --drafter: standalone qwen3_5_mtp drafter (MLX naming, no model.language_model
# prefix, fused experts under switch_mlp, fc = the MTP fusion write to hidden).
# Same 2048 residual basis -> same direction applies.
DRAFTER_COL_PATTERNS = [
    r"^layers\.\d+\.self_attn\.o_proj\.weight$",
    r"^layers\.\d+\.mlp\.shared_expert\.down_proj\.weight$",
    r"^fc\.weight$",
]
DRAFTER_EXPERT_PATTERNS = [r"^layers\.\d+\.mlp\.switch_mlp\.down_proj\.weight$"]


def classify(key, include_mtp, drafter=False):
    if drafter:
        if any(re.match(p, key) for p in DRAFTER_COL_PATTERNS):
            return "col"
        if any(re.match(p, key) for p in DRAFTER_EXPERT_PATTERNS):
            return "expert"
        return None
    if key == EMBED_KEY:
        return "row"
    cols = COL_PATTERNS + (MTP_COL_PATTERNS if include_mtp else [])
    exps = EXPERT_PATTERNS + (MTP_EXPERT_PATTERNS if include_mtp else [])
    if any(re.match(p, key) for p in cols):
        return "col"
    if any(re.match(p, key) for p in exps):
        return "expert"
    return None


def orthogonalize(w, r, mode):
    """Remove component along unit vector r (fp32) from weight w. Returns same dtype."""
    dt = w.dtype
    wf = w.astype(mx.float32)
    if mode == "row":          # [vocab, hidden] : each row in hidden space
        proj = mx.einsum("vh,h->v", wf, r)
        wf = wf - mx.einsum("v,h->vh", proj, r)
    elif mode == "col":        # [hidden, in] : (I - r r^T) W
        proj = mx.einsum("h,hi->i", r, wf)
        wf = wf - mx.einsum("h,i->hi", r, proj)
    elif mode == "expert":     # [E, hidden, interm] : per-expert (I - r r^T) W[e]
        proj = mx.einsum("h,ehm->em", r, wf)
        wf = wf - mx.einsum("h,em->ehm", r, proj)
    else:
        raise ValueError(mode)
    return wf.astype(dt)


def read_metadata(shard_path):
    """Return the __metadata__ dict from a safetensors file header (or {})."""
    with open(shard_path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    return header.get("__metadata__", {}) or {}


def load_direction(path, layer_arg):
    """directions.safetensors holds one [hidden] vector per layer key 'L{idx}'
    plus optional 'norms'. Returns a normalized fp32 [hidden] vector."""
    d = mx.load(str(path))
    if layer_arg == "auto":
        # pick max-norm layer within the middle 40%-80% depth band
        idxs = sorted(int(k[1:]) for k in d if re.match(r"^L\d+$", k))
        lo, hi = int(0.4 * len(idxs)), int(0.8 * len(idxs))
        band = idxs[lo:hi] or idxs
        best = max(band, key=lambda i: float(mx.linalg.norm(d[f"L{i}"].astype(mx.float32))))
        print(f"[auto] selected layer {best} "
              f"(norm {float(mx.linalg.norm(d[f'L{best}'].astype(mx.float32))):.4f})")
        vec = d[f"L{best}"]
    else:
        vec = d[f"L{int(layer_arg)}"]
    vec = vec.astype(mx.float32)
    return vec / mx.linalg.norm(vec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--direction", required=True, help="directions.safetensors from extract step")
    ap.add_argument("--layer", default="auto", help="'auto' or an integer layer index")
    ap.add_argument("--include-mtp", action="store_true", help="also ablate the built-in MTP head")
    ap.add_argument("--drafter", action="store_true", help="src is a standalone qwen3_5_mtp drafter (MLX naming)")
    ap.add_argument("--dry-run", action="store_true", help="list targets and exit, write nothing")
    args = ap.parse_args()

    src = Path(args.src).expanduser()
    dst = Path(args.dst).expanduser()
    idx_path = src / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.load(open(idx_path))["weight_map"]
    else:  # single-file / unindexed model (e.g. the drafter): map each tensor to its shard
        idx = {}
        for sf in sorted(src.glob("*.safetensors")):
            with open(sf, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            for k in hdr:
                if k != "__metadata__":
                    idx[k] = sf.name

    # group keys by shard, tag with edit mode
    shards = {}
    counts = {"row": 0, "col": 0, "expert": 0}
    for key, shard in idx.items():
        mode = classify(key, args.include_mtp, args.drafter)
        if mode:
            shards.setdefault(shard, []).append((key, mode))
            counts[mode] += 1
    print(f"targets: {counts['row']} embed, {counts['col']} 2D-proj, "
          f"{counts['expert']} fused-expert tensors across {len(shards)} shards"
          + ("  (+MTP)" if args.include_mtp else ""))

    if args.dry_run:
        for shard in sorted(shards):
            for key, mode in shards[shard]:
                print(f"  [{mode:6}] {key}")
        return

    r = load_direction(Path(args.direction).expanduser(), args.layer)
    assert r.shape == (HIDDEN,), f"direction must be [{HIDDEN}], got {r.shape}"

    dst.mkdir(parents=True, exist_ok=True)
    all_shards = sorted(set(idx.values()))
    for si, shard in enumerate(all_shards, 1):
        tensors = mx.load(str(src / shard))
        edits = shards.get(shard, [])
        for key, mode in edits:
            tensors[key] = orthogonalize(tensors[key], r, mode)
        meta = read_metadata(src / shard)
        meta.setdefault("format", "pt")
        mx.save_safetensors(str(dst / shard), tensors, metadata=meta)
        print(f"  shard {si}/{len(all_shards)} {shard}: edited {len(edits)} tensors")

    # copy everything that isn't a weight shard (config, tokenizer, index, ...)
    for f in src.iterdir():
        if f.suffix == ".safetensors":
            continue
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    print(f"\nabliterated model written to {dst}")
    print("next: strip vision -> mlx quantize. lm_head/gate_up/router/norms untouched.")


if __name__ == "__main__":
    main()
