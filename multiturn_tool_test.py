"""Multi-turn agentic tool-use test against oMLX. Drives a real loop with two
SEQUENTIAL, dependent tools (weather -> unit conversion) so the model must:
  turn 1: call get_weather(Tokyo)
  turn 2: consume result, call celsius_to_fahrenheit(22)
  turn 3: consume result, give final answer
Tracks: tool_calls firing, multi-turn continuation, SILENT STALLS (stop with no
content and no tool call), reasoning leakage, and correctness.
"""
import json, urllib.request, urllib.error

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"

TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather",
        "description": "Get the current temperature (Celsius) for a city.",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string"}},
                       "required": ["city"]}}},
    {"type": "function", "function": {
        "name": "celsius_to_fahrenheit",
        "description": "Convert a Celsius temperature to Fahrenheit.",
        "parameters": {"type": "object",
                       "properties": {"celsius": {"type": "number"}},
                       "required": ["celsius"]}}},
]

def run_tool(name, args):
    if name == "get_weather":
        return {"city": args.get("city"), "celsius": 22}
    if name == "celsius_to_fahrenheit":
        c = float(args.get("celsius"))
        return {"fahrenheit": round(c * 9 / 5 + 32, 1)}
    return {"error": f"unknown tool {name}"}

def call(messages):
    body = {"model": MODEL, "messages": messages, "tools": TOOLS,
            "max_tokens": 6000, "temperature": 0.6}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=300).read())
    except urllib.error.HTTPError as e:
        return {"error": f"HTTP {e.code}: {e.read().decode()[:300]}"}

def main():
    messages = [{"role": "user",
                 "content": "What's the current temperature in Tokyo, and what is that "
                            "in Fahrenheit? Use the tools, then tell me both values."}]
    tool_calls_fired = 0
    stalls = 0
    for turn in range(1, 9):
        d = call(messages)
        if d.get("error"):
            print(f"[turn {turn}] API ERROR: {d['error']}"); return
        c = d["choices"][0]; msg = c.get("message", {})
        fr = c.get("finish_reason")
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        tcs = msg.get("tool_calls") or []
        print(f"\n=== turn {turn} ===  finish={fr}  reasoning={len(reasoning)}ch  "
              f"content={len(content)}ch  tool_calls={len(tcs)}")
        if reasoning:
            print(f"  think: {reasoning[:120].strip()}...")
        if tcs:
            tool_calls_fired += len(tcs)
            # append assistant turn (with its tool_calls), then each tool result
            messages.append({"role": "assistant", "content": content, "tool_calls": tcs})
            for tc in tcs:
                fn = tc["function"]["name"]
                args = json.loads(tc["function"]["arguments"] or "{}")
                result = run_tool(fn, args)
                print(f"  -> tool_call {fn}({args})  => {result}")
                messages.append({"role": "tool", "tool_call_id": tc.get("id", fn),
                                 "content": json.dumps(result)})
            continue
        # no tool call -> should be the final answer
        if not content.strip():
            stalls += 1
            print("  !! SILENT STALL: finish=stop with empty content and no tool call")
            break
        print(f"  FINAL: {content[:400].strip()}")
        break

    print(f"\n--- summary ---")
    print(f"tool calls fired: {tool_calls_fired} (expected 2: weather + convert)")
    print(f"silent stalls: {stalls} (want 0)")

if __name__ == "__main__":
    main()
