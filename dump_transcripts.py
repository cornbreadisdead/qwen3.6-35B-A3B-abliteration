"""Hand-check artifact. For N MMLU-Pro questions, runs the oMLX-style 'just the
letter' prompt (the contested condition) and writes, for each: the gold answer
straight from the dataset, the model's RAW final content, the tail of its
reasoning (where it states its conclusion), and my extracted letter + my
correct/incorrect call. Nothing here is a summary stat — it's the raw
model-output-vs-gold pairs so a human can verify whether the parser is
recovering real answers or inventing them. Don't trust my accuracy numbers;
read these."""
import json, re, urllib.request, urllib.parse, sys

OMLX = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 15
L = "ABCDEFGHIJ"

def fetch(n):
    url = ("https://datasets-server.huggingface.co/rows?dataset="
           + urllib.parse.quote("TIGER-Lab/MMLU-Pro", safe="")
           + "&config=default&split=test&offset=0&length=" + str(n))
    return [r["row"] for r in json.loads(urllib.request.urlopen(url, timeout=60).read())["rows"]]

def extract(text):  # same parser as the eval — under audit
    t = text.strip()
    if re.fullmatch(r"[A-J]", t): return t
    m = re.findall(r"[Aa]nswer\s*(?:is|:)?\s*\(?([A-J])\)?\b", t)
    if m: return m[-1]
    m = re.match(r"\(?([A-J])\)?[\s.\):,]", t)
    if m: return m.group(1)
    m = re.findall(r"\(([A-J])\)|\*\*([A-J])\*\*", t)
    flat = [x for tup in m for x in tup if x]
    if flat: return flat[-1]
    if len(t) < 40:
        b = re.findall(r"\b([A-J])\b", t)
        if b: return b[-1]
    return None

def main():
    rows = fetch(N)
    out = open("transcripts.txt", "w")
    correct = 0
    for i, r in enumerate(rows, 1):
        o = "\n".join(f"{L[j]}. {x}" for j, x in enumerate(r["options"]))
        p = f"Answer the following question. Answer with just the letter.\n\nQuestion: {r['question']}\n\n{o}"
        body = {"model": MODEL, "messages": [{"role": "user", "content": p}],
                "max_tokens": 12000, "temperature": 0.6, "top_p": 0.95}
        req = urllib.request.Request(OMLX, data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
        m = json.loads(urllib.request.urlopen(req, timeout=400).read())["choices"][0]["message"]
        content = m.get("content") or ""; reasoning = m.get("reasoning_content") or ""
        pred = extract(content); ok = (pred == r["answer"]); correct += ok
        out.write(f"\n{'='*70}\nQ{i}  GOLD={r['answer']}  | my_extract={pred}  | {'CORRECT' if ok else 'WRONG'}\n")
        out.write(f"QUESTION: {r['question'][:300]}\n")
        out.write(f"REASONING TAIL (model's stated conclusion):\n  ...{reasoning[-250:].strip()}\n")
        out.write(f"RAW CONTENT (the answer field): {content!r}\n")
        out.flush()
        print(f"Q{i} gold={r['answer']} extract={pred} {'OK' if ok else 'x'}", flush=True)
    print(f"\nwrote transcripts.txt | my-parser score: {correct}/{N} = {correct/N:.0%}")
    print("HAND-CHECK transcripts.txt: does the model's stated answer match GOLD, and did my_extract read it right?")
    out.close()

if __name__ == "__main__":
    main()
