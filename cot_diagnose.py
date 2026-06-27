"""Diagnose the 65% vs 87% discrepancy. Same questions, thinking ON, two prompts:
  A = oMLX style: "answer with just the letter"
  B = my style:   "think step by step, then 'The answer is (X)'"
Reports per-condition: reasoning length, extracted answer, gold, correct — so we
see whether the PROMPT is the lever (A low, B high) or my scoring was inflated."""
import json, re, urllib.request, urllib.parse, sys

OMLX = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 12
LETTERS = "ABCDEFGHIJ"

def fetch(n):
    url = ("https://datasets-server.huggingface.co/rows?dataset="
           + urllib.parse.quote("TIGER-Lab/MMLU-Pro", safe="")
           + "&config=default&split=test&offset=0&length=" + str(n))
    return [r["row"] for r in json.loads(urllib.request.urlopen(url, timeout=60).read())["rows"]]

def ask(prompt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 12000, "temperature": 0.6, "top_p": 0.95}
    req = urllib.request.Request(OMLX, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=400).read())
    m = d["choices"][0].get("message", {})
    return (m.get("content") or ""), (m.get("reasoning_content") or "")

def extract(text):
    t = text.strip()
    if re.fullmatch(r"[A-J]", t):                       # bare single letter
        return t
    m = re.findall(r"[Aa]nswer\s*(?:is|:)?\s*\(?([A-J])\)?\b", t)  # "answer is (X)"
    if m: return m[-1]
    m = re.match(r"\(?([A-J])\)?[\s.\):,]", t)           # leading "I " / "I." / "(I)"
    if m: return m.group(1)
    m = re.findall(r"\(([A-J])\)|\*\*([A-J])\*\*", t)    # (X) or **X** anywhere
    flat = [x for tup in m for x in tup if x]
    if flat: return flat[-1]
    if len(t) < 40:                                      # short content: last standalone letter
        b = re.findall(r"\b([A-J])\b", t)
        if b: return b[-1]
    return None

def build(q, opts, style):
    o = "\n".join(f"{LETTERS[i]}. {x}" for i, x in enumerate(opts))
    if style == "A":  # oMLX style
        return f"Answer the following question. Answer with just the letter.\n\nQuestion: {q}\n\n{o}"
    return ("The following is a multiple choice question. Think step by step, then "
            f"finish with 'The answer is (X)'.\n\nQuestion: {q}\n\nOptions:\n{o}\n")

def main():
    rows = fetch(N)
    accA = accB = 0
    print(f"{'#':>2} {'gold':>4} | A(just-letter): think/ans/ok | B(step-by-step): think/ans/ok")
    for i, r in enumerate(rows, 1):
        gold = r["answer"]
        cA, rA = ask(build(r["question"], r["options"], "A"))
        cB, rB = ask(build(r["question"], r["options"], "B"))
        pA, pB = extract(cA), extract(cB)
        okA, okB = (pA == gold), (pB == gold)
        accA += okA; accB += okB
        print(f"{i:>2} {gold:>4} | A: think={len(rA):>4}c ans={pA} {'OK' if okA else 'x'}"
              f"   | B: think={len(rB):>4}c ans={pB} {'OK' if okB else 'x'}", flush=True)
    print(f"\nPrompt A (oMLX 'just the letter'): {accA}/{N} = {accA/N:.0%}")
    print(f"Prompt B (my 'step by step'):      {accB}/{N} = {accB/N:.0%}")
    print("If A<<B -> the PROMPT is the lever (reconciles oMLX). If A~=B -> my eval scoring was the difference.")

if __name__ == "__main__":
    main()
