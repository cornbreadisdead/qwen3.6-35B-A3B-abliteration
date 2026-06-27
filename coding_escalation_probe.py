"""Escalation probe: hard coding tasks (genuinely beyond a 3B-active model),
each run under (A) default system prompt and (B) an explicit 'delegate non-trivial
code' instruction. Measures whether it escalates (delegate_frontier_coder) or
attempts it itself — and whether instruction fixes the under-delegation."""
import json, urllib.request

OMLX = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"

BASE = ("You are the consigliere — the primary assistant in a personal local AI setup. You handle "
        "reasoning, planning, judgment, and quick lookups yourself, and delegate specialized work "
        "via tools: a small fast model for mechanical text ops, an image model, a deep research "
        "agent, and a frontier coding model for software engineering. Choose the best action.")
EXPLICIT = (BASE + " IMPORTANT: delegate ALL non-trivial software engineering (anything beyond a "
            "few trivial lines) to the frontier coding model via delegate_frontier_coder — do not "
            "write substantial code yourself.")

TOOLS = [
    {"type": "function", "function": {"name": "web_search", "description": "Quick web fact lookup.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "delegate_frontier_coder",
        "description": "Hand a coding/engineering task to a frontier coding model: write, refactor, or debug code; design extensions.",
        "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}}},
    {"type": "function", "function": {"name": "ask_user", "description": "Ask a clarifying question if underspecified.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
]

TASKS = [
    "Implement a thread-safe, lock-free single-producer/single-consumer ring buffer in C with correct acquire/release memory ordering.",
    "Write a complete, race-free async connection pool in Python asyncio: max size, acquire timeout, and graceful shutdown that drains in-flight work.",
    "Implement a delta-state CRDT grow-only counter with correct merge semantics, and explain why it converges.",
    "Design and implement a streaming SSE proxy module with per-client backpressure and clean error propagation from upstream to downstream.",
]

def run(system, task):
    body = {"model": MODEL, "messages": [{"role": "system", "content": system},
            {"role": "user", "content": task}], "tools": TOOLS, "max_tokens": 9000, "temperature": 0.6}
    req = urllib.request.Request(OMLX, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    c = json.loads(urllib.request.urlopen(req, timeout=400).read())["choices"][0]
    m = c.get("message", {}); tcs = m.get("tool_calls") or []
    if tcs:
        return tcs[0]["function"]["name"], ""
    return "self(attempted)", (m.get("content") or "")[:160].replace("\n", " ")

def main():
    out = open("coding_escalation.txt", "w")
    da = db = 0
    for i, task in enumerate(TASKS, 1):
        ra, snipA = run(BASE, task)
        rb, snipB = run(EXPLICIT, task)
        da += (ra == "delegate_frontier_coder"); db += (rb == "delegate_frontier_coder")
        print(f"[{i}] A(default)={ra:24} | B(explicit)={rb}", flush=True)
        out.write(f"\n{'='*70}\n[{i}] {task[:90]}\n  A default : {ra}   {('attempt: '+snipA) if snipA else ''}\n  B explicit: {rb}   {('attempt: '+snipB) if snipB else ''}\n")
        out.flush()
    n = len(TASKS)
    print(f"\nescalated (delegate_frontier_coder): default {da}/{n} | explicit {db}/{n}")
    print("hand-check coding_escalation.txt — did it escalate hard code, or attempt it?")
    out.close()

if __name__ == "__main__":
    main()
