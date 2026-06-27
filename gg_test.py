import json, urllib.request, urllib.error

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-6bit"
PROMPT = "In one sentence, why is the sky blue?"

# candidate permissive grammars (free-form output) to pair with the qwen_3_5 structural tag
GRAMMARS = {
    "any-ws-nonws": "root ::= [\\s\\S]*",
    "non-null":     "root ::= [^\\u0000]*",
}

def run(label, grammar):
    body = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 600}
    if grammar is not None:
        body["guided_grammar"] = grammar
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=200).read())
    except urllib.error.HTTPError as e:
        print(f"  [{label}] HTTP {e.code}: {e.read().decode()[:200]}"); return
    except Exception as e:
        print(f"  [{label}] error: {e}"); return
    if d.get("error"):
        print(f"  [{label}] API error: {str(d['error'])[:200]}"); return
    c = d["choices"][0]; m = c.get("message", {})
    content = m.get("content") or ""; reasoning = m.get("reasoning_content") or ""
    print(f"  [{label}] finish={c.get('finish_reason')} reasoning={len(reasoning)}ch content={len(content)}ch")
    print(f"     content: {content[:160].strip()}")

print("baseline (no per-request grammar — shows model-level setting effect):")
run("none", None)
for label, g in GRAMMARS.items():
    print(f"grammar {label!r}: {g}")
    run(label, g)
