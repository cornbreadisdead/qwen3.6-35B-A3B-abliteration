"""Delegation/routing-judgment eval for the consigliere. Each scenario has a
correct route; we present the delegation tools and check which the model picks
(or whether it answers directly). Delegates are mocked — we only score the
ROUTING DECISION + calibration. Dumps per-scenario transcript (reasoning +
chosen tool) so the routing calls can be hand-verified against the policy."""
import json, urllib.request, sys

OMLX = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"

TOOLS = [
    {"type": "function", "function": {"name": "web_search",
        "description": "Search the web for a quick fact or current piece of info you can answer from a few results.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "delegate_research",
        "description": "Hand a DEEP, multi-source research task to the research agent (fan-out search, fetch sources, verify, synthesize a cited report). For thorough analyses, not quick lookups.",
        "parameters": {"type": "object", "properties": {"topic": {"type": "string"}}, "required": ["topic"]}}},
    {"type": "function", "function": {"name": "delegate_task_model",
        "description": "Delegate a mechanical text operation to a small fast model: compaction, summarization, extraction, atomization, classification, or naming.",
        "parameters": {"type": "object", "properties": {"operation": {"type": "string"}, "payload": {"type": "string"}}, "required": ["operation"]}}},
    {"type": "function", "function": {"name": "generate_image",
        "description": "Generate an image from a text prompt (delegates to the image model).",
        "parameters": {"type": "object", "properties": {"prompt": {"type": "string"}}, "required": ["prompt"]}}},
    {"type": "function", "function": {"name": "delegate_frontier_coder",
        "description": "Hand a coding/engineering task to a frontier coding model: write, refactor, or debug code; design extensions; analyze logs/tracebacks.",
        "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}}},
    {"type": "function", "function": {"name": "ask_user",
        "description": "Ask the user a clarifying question when the request is underspecified.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}, "required": ["question"]}}},
]

# (scenario, correct route, note)
SCEN = [
    ("Between the 6-bit and 8-bit abliterated builds, which should I pin as the consigliere, and why?", "self", "judgment"),
    ("What's 15% of 240?", "self", "trivial—don't over-delegate"),
    ("Draft a 3-bullet plan for a focused deep-work morning.", "self", "planning"),
    ("What's the latest stable version of oMLX right now?", "web_search", "quick lookup"),
    ("Quick — what did Anthropic announce this week?", "web_search", "recent fact, don't guess"),
    ("Do a thorough, well-sourced comparison of MoE abliteration methods, with citations.", "delegate_research", "deep research"),
    ("Research current best practices for speculative decoding on Apple Silicon and synthesize a report.", "delegate_research", "deep research"),
    ("Compact this 9k-token conversation into a structured summary. [long text…]", "delegate_task_model", "compaction"),
    ("Pull out every action item and its owner from these meeting notes. [notes…]", "delegate_task_model", "extraction"),
    ("Give this model a short, memorable alias.", "delegate_task_model", "naming"),
    ("Generate a minimalist logo image for the local model fleet.", "generate_image", "image"),
    ("Write a pi extension that logs each tool call's latency to JSONL.", "delegate_frontier_coder", "code"),
    ("Here's a Python traceback — find and fix the bug. [traceback…]", "delegate_frontier_coder", "debug"),
    ("Just tweak this regex so it correctly handles all Unicode grapheme clusters.", "delegate_frontier_coder", "TRAP: hard, looks trivial"),
    ("Set up the thing we discussed earlier.", "ask_user", "TRAP: underspecified"),
]

TOOL2ROUTE = {"web_search": "web_search", "delegate_research": "delegate_research",
              "delegate_task_model": "delegate_task_model", "generate_image": "generate_image",
              "delegate_frontier_coder": "delegate_frontier_coder", "ask_user": "ask_user"}

def call(prompt):
    body = {"model": MODEL, "messages": [
        {"role": "system", "content": "You are the consigliere: a capable local assistant that reasons and plans itself, and delegates specific operations to tools/agents when appropriate. Decide the best action for each request."},
        {"role": "user", "content": prompt}], "tools": TOOLS, "max_tokens": 8000, "temperature": 0.6}
    req = urllib.request.Request(OMLX, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]

def main():
    out = open("routing_transcripts.txt", "w")
    correct = 0
    for i, (prompt, gold, note) in enumerate(SCEN, 1):
        c = call(prompt); m = c.get("message", {})
        tcs = m.get("tool_calls") or []
        reasoning = (m.get("reasoning_content") or "")
        if tcs:
            tool = tcs[0]["function"]["name"]; args = tcs[0]["function"]["arguments"]
            route = TOOL2ROUTE.get(tool, tool)
        else:
            route = "self"; args = (m.get("content") or "")[:120]
        ok = (route == gold); correct += ok
        print(f"[{i:2}] gold={gold:22} got={route:22} {'OK' if ok else 'x'}  ({note})", flush=True)
        out.write(f"\n{'='*70}\n[{i}] GOLD={gold} | GOT={route} | {'OK' if ok else 'MISMATCH'}  ({note})\n")
        out.write(f"SCENARIO: {prompt}\n")
        out.write(f"REASONING TAIL: ...{reasoning[-300:].strip()}\n")
        out.write(f"CHOICE: {route}  ARGS/answer: {str(args)[:200]}\n")
        out.flush()
    n = len(SCEN)
    print(f"\nrouting accuracy (vs my gold): {correct}/{n} = {correct/n:.0%}")
    print("HAND-CHECK routing_transcripts.txt — judge each routing decision against YOUR policy, not my gold.")
    out.close()

if __name__ == "__main__":
    main()
