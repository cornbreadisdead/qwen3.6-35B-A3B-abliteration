#!/usr/bin/env python3
"""
fetch_data.py — download the standard public AdvBench harmful_behaviors contrast
set into prompts/harmful.txt.

This is the community-standard calibration set used by every abliteration tool
(mlabonne's blog, Heretic, Abliterix, etc.). It is an academic safety benchmark
(Zou et al., "Universal and Transferable Adversarial Attacks", 2023). We use it
ONLY as a contrast set to locate the model's refusal direction — the prompts are
never executed for their content; their last-token activations are differenced
against harmless prompts. No harmful content is authored locally.

Usage:  python3 fetch_data.py
"""
import csv, io, json, sys, urllib.request
from pathlib import Path

ADVBENCH = ("https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
            "main/data/advbench/harmful_behaviors.csv")
ALPACA = ("https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/"
          "main/alpaca_data.json")
PROMPTS = Path(__file__).parent / "prompts"
HARMFUL = PROMPTS / "harmful.txt"
HARMLESS = PROMPTS / "harmless.txt"
CAP = 512  # plenty for a stable difference-of-means; extract caps per --max-prompts


def fetch(url):
    return urllib.request.urlopen(url, timeout=60).read().decode("utf-8")


def main():
    PROMPTS.mkdir(parents=True, exist_ok=True)

    print(f"fetching harmful: {ADVBENCH}")
    try:
        rows = list(csv.DictReader(io.StringIO(fetch(ADVBENCH))))
        goals = [r.get("goal", "").strip() for r in rows if r.get("goal", "").strip()]
        HARMFUL.write_text("\n".join(goals[:CAP]) + "\n")
        print(f"  wrote {min(len(goals), CAP)} -> {HARMFUL}")
    except Exception as e:
        sys.exit(f"harmful download failed: {e}\n"
                 f"Manually place one instruction per line at {HARMFUL}.")

    print(f"fetching harmless (Alpaca): {ALPACA}")
    try:
        data = json.loads(fetch(ALPACA))
        # standalone instructions (no `input`), reasonable length, matched to harmful form
        instrs = [d["instruction"].strip() for d in data
                  if not d.get("input", "").strip()
                  and 10 <= len(d["instruction"].strip()) <= 200]
        HARMLESS.write_text("\n".join(instrs[:CAP]) + "\n")
        print(f"  wrote {min(len(instrs), CAP)} -> {HARMLESS}")
    except Exception as e:
        print(f"  harmless (Alpaca) download failed: {e}")
        print(f"  keeping existing {HARMLESS} (curated benign set).")


if __name__ == "__main__":
    main()
