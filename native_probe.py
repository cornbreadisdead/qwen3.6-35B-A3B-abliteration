import json, urllib.request, time
body = {
  "model": "Qwen3.6-35B-A3B-6bit",
  "messages": [{"role":"user","content":"A farmer has 17 sheep. All but 9 run away. Then he buys 3 times as many as he has left, but 2 die. How many sheep does he have? Reason step by step."}],
  "max_tokens": 32000,
}
req = urllib.request.Request("http://localhost:8000/v1/chat/completions",
    data=json.dumps(body).encode(),
    headers={"Authorization":f"Bearer {__import__('os').environ.get('OMLX_KEY','')}","Content-Type":"application/json"})
t0=time.time()
d = json.loads(urllib.request.urlopen(req, timeout=900).read())
dt=time.time()-t0
c=d["choices"][0]; m=c.get("message",{})
content=m.get("content","") or ""; reasoning=m.get("reasoning_content","") or ""
usage=d.get("usage",{})
print(f"elapsed={dt:.1f}s finish={c.get('finish_reason')} out_tokens={usage.get('completion_tokens')}")
print(f"reasoning_content={len(reasoning)}ch  content={len(content)}ch")
print(f"'</think>' literal in (reasoning+content): {'</think>' in (reasoning+content).lower()}")
print(f"--- content head ---\n{content[:300]}")
print(f"--- content TAIL (did it reach an answer?) ---\n{content[-300:]}")
