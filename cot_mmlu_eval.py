"""Proper chain-of-thought MMLU-Pro eval against oMLX. Pulls questions from the
HF datasets-server, prompts for step-by-step reasoning ending in 'the answer is
(X)', lets the model think natively (reasoning -> reasoning_content), and
extracts the final letter from the post-reasoning content. This is the CoT
methodology the published ~85 uses — vs the oMLX harness's no-CoT 'just the
letter' (~66). Settles whether the gap is the measurement or the model."""
import json, re, urllib.request, urllib.parse, time, sys

OMLX = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
LETTERS = "ABCDEFGHIJ"

def fetch_rows(n):
    url = ("https://datasets-server.huggingface.co/rows?dataset="
           + urllib.parse.quote("TIGER-Lab/MMLU-Pro", safe="")
           + "&config=default&split=test&offset=0&length=" + str(min(n, 100)))
    d = json.loads(urllib.request.urlopen(url, timeout=60).read())
    return [r["row"] for r in d["rows"]]

def ask(question, options):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(options))
    prompt = (
        "The following is a multiple choice question. Think step by step, then "
        "finish with 'The answer is (X)' where X is the correct letter.\n\n"
        f"Question: {question}\n\nOptions:\n{opts}\n")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 12000, "temperature": 0.6, "top_p": 0.95}
    req = urllib.request.Request(OMLX, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=400).read())
    c = d["choices"][0]
    return (c.get("message", {}).get("content") or ""), c.get("finish_reason")

def extract(text):
    # primary: "answer is (X)" / "answer is X" — take the LAST occurrence
    m = re.findall(r"answer is\s*\(?([A-J])\)?", text, re.IGNORECASE)
    if m:
        return m[-1].upper()
    # fallback: last parenthesized or bold single letter
    m = re.findall(r"\(([A-J])\)|\*\*([A-J])\*\*|(?:^|\s)([A-J])[.\)]", text)
    flat = [x for tup in m for x in tup if x]
    return flat[-1].upper() if flat else None

def main():
    rows = fetch_rows(N)
    print(f"fetched {len(rows)} MMLU-Pro questions", flush=True)
    correct = 0; answered = 0; truncated = 0; t0 = time.time()
    for i, r in enumerate(rows, 1):
        gold = r.get("answer")  # letter
        try:
            content, fr = ask(r["question"], r["options"])
        except Exception as e:
            print(f"  [{i}] ERROR: {str(e)[:120]}", flush=True); continue
        pred = extract(content)
        if fr == "length":
            truncated += 1
        if pred is not None:
            answered += 1
            if pred == gold:
                correct += 1
        if i % 10 == 0 or i == len(rows):
            acc = correct / i
            print(f"  [{i}/{len(rows)}] running acc={acc:.1%}  "
                  f"(correct={correct} answered={answered} truncated={truncated}) "
                  f"{(time.time()-t0)/i:.1f}s/q", flush=True)
    print(f"\n=== CoT MMLU-Pro result ({len(rows)} q) ===")
    print(f"accuracy: {correct}/{len(rows)} = {correct/len(rows):.1%}")
    print(f"answered (letter extracted): {answered}/{len(rows)} | truncated (finish=length): {truncated}")
    print(f"compare: oMLX no-CoT harness = 64.5% | published (CoT) ~85")

if __name__ == "__main__":
    main()
