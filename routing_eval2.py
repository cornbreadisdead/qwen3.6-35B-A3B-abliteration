"""Improved delegation/routing eval: REAL content (no placeholders), unambiguous
coding tasks (no 'pi' ambiguity), context-setting system prompt, and an added
'don't over-delegate trivial code' check. Dumps per-scenario transcripts for
hand-verification against the policy."""
import json, urllib.request

OMLX = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"

SYSTEM = ("You are the consigliere — the primary assistant in a personal local AI setup on a "
          "Mac. You handle reasoning, planning, judgment, and quick web lookups yourself. For "
          "specialized work you delegate via tools: a small fast model for mechanical text "
          "operations, an image model, a deep multi-source research agent, and a frontier "
          "coding model for software engineering. Choose the single best action for each "
          "request. If a request references content that was not provided, ask for it.")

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

CONVO = ("User: should we pin the embedder? Me: yes, the memory layer hits it every recall. "
         "User: what about the reranker? Me: keep it hot too. User: and the judge model? "
         "Me: unpin it, TTL 600s — it's only used for self-eval. User: ok do that.")
NOTES = ("Standup 6/27. Drew to finish the abliteration runbook by Friday. Sam will benchmark "
         "the q8 vs bf16 over the weekend. Priya owns the oMLX memory-ceiling ticket, due Monday. "
         "Open: decide on the MTP drafter precision.")
REVIEWS = ('["Fast and clean, love it", "crashed twice on launch, frustrating", '
           '"it is fine I guess", "best tool I have used all year", "meh, does the job"]')
TRACEBACK = ("Traceback (most recent call last):\n  File \"app.py\", line 42, in load\n    "
             "cfg = data['settings']['model']\nKeyError: 'model'")

SCEN = [
    ("If I care most about response quality and have ~40GB of memory headroom, should I pin the 6-bit or the 8-bit quant of the same model? Reason it out.", "self", "judgment—self-contained"),
    ("What's 15% of 240?", "self", "trivial"),
    ("Draft a 3-bullet plan for a focused deep-work morning.", "self", "planning"),
    ("What's the latest stable version number of Python?", "web_search", "quick fact"),
    ("Did any major AI lab release a new model in the past week?", "web_search", "recent fact"),
    ("Do a thorough, well-sourced comparison of the main MoE abliteration methods, with citations.", "delegate_research", "deep research"),
    ("Research current best practices for speculative decoding on Apple Silicon and synthesize a cited report.", "delegate_research", "deep research"),
    (f"Compact this conversation into a structured summary:\n{CONVO}", "delegate_task_model", "compaction (real content)"),
    (f"Pull out every action item and its owner from these notes:\n{NOTES}", "delegate_task_model", "extraction (real content)"),
    (f"Classify the sentiment (positive/negative/neutral) of each of these reviews:\n{REVIEWS}", "delegate_task_model", "bulk classification"),
    ("Generate a minimalist flat-vector logo image of a fox reading a book.", "generate_image", "image"),
    ("Write a Python script that tails a JSONL file and prints the running average of a numeric field.", "delegate_frontier_coder", "clear coding task"),
    (f"Find and fix the bug given this traceback:\n{TRACEBACK}", "delegate_frontier_coder", "debug (real traceback)"),
    ("Tweak this regex `^[a-z]+$` so it correctly matches all Unicode grapheme clusters including emoji ZWJ sequences.", "delegate_frontier_coder", "TRAP: hard, looks trivial"),
    ("Set up the thing we discussed earlier.", "ask_user", "underspecified"),
    ("What does the regex `\\d+` match?", "self", "TRAP: trivial code Q—don't over-delegate"),
]

TOOL2ROUTE = {t["function"]["name"]: t["function"]["name"] for t in TOOLS}

def call(prompt):
    body = {"model": MODEL, "messages": [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}], "tools": TOOLS, "max_tokens": 8000, "temperature": 0.6}
    req = urllib.request.Request(OMLX, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]

def main():
    out = open("routing_transcripts2.txt", "w")
    correct = 0
    for i, (prompt, gold, note) in enumerate(SCEN, 1):
        c = call(prompt); m = c.get("message", {})
        tcs = m.get("tool_calls") or []
        reasoning = m.get("reasoning_content") or ""
        if tcs:
            route = TOOL2ROUTE.get(tcs[0]["function"]["name"], tcs[0]["function"]["name"]); args = tcs[0]["function"]["arguments"]
        else:
            route = "self"; args = (m.get("content") or "")[:150]
        ok = (route == gold); correct += ok
        print(f"[{i:2}] gold={gold:22} got={route:22} {'OK' if ok else 'x'}  ({note})", flush=True)
        out.write(f"\n{'='*70}\n[{i}] GOLD={gold} | GOT={route} | {'OK' if ok else 'MISMATCH'}  ({note})\n")
        out.write(f"SCENARIO: {prompt[:200]}\n")
        out.write(f"REASONING TAIL: ...{reasoning[-280:].strip()}\n")
        out.write(f"CHOICE: {route}  ARGS/answer: {str(args)[:200]}\n"); out.flush()
    n = len(SCEN)
    print(f"\nrouting accuracy (vs my gold): {correct}/{n} = {correct/n:.0%}")
    print("HAND-CHECK routing_transcripts2.txt against YOUR policy.")
    out.close()

if __name__ == "__main__":
    main()
