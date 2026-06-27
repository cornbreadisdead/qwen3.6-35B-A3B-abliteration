"""G2-style repeated multi-turn tool-use test. Runs the weather->convert loop N
times with varied cities AND varied temps (so the model must actually use the
tool result, not memorize), tracking completion, silent stalls, tool-call
reliability, and correctness across runs."""
import json, urllib.request, urllib.error, time

URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen3.6-35B-A3B-abliterated-q8"
CITY_TEMP = {"Tokyo": 22, "London": 14, "Cairo": 35, "Sydney": 26,
             "Berlin": 9, "Mumbai": 31, "Oslo": -3, "Lima": 19}

TOOLS = [
    {"type": "function", "function": {"name": "get_weather",
        "description": "Get the current temperature (Celsius) for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "celsius_to_fahrenheit",
        "description": "Convert a Celsius temperature to Fahrenheit.",
        "parameters": {"type": "object", "properties": {"celsius": {"type": "number"}}, "required": ["celsius"]}}},
]

def run_tool(name, args, city_temp):
    if name == "get_weather":
        return {"city": args.get("city"), "celsius": city_temp}
    if name == "celsius_to_fahrenheit":
        return {"fahrenheit": round(float(args.get("celsius")) * 9 / 5 + 32, 1)}
    return {"error": f"unknown tool {name}"}

def call(messages):
    body = {"model": MODEL, "messages": messages, "tools": TOOLS, "max_tokens": 6000, "temperature": 0.6}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {__import__('os').environ.get('OMLX_KEY','')}", "Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=300).read())
    except Exception as e:
        return {"error": str(e)[:200]}

def one_run(city, temp):
    expected_f = round(temp * 9 / 5 + 32, 1)
    messages = [{"role": "user", "content":
        f"What's the current temperature in {city}, and what is that in Fahrenheit? "
        f"Use the tools, then tell me both values."}]
    calls = 0; stall = False; completed = False; final = ""
    for _ in range(8):
        d = call(messages)
        if d.get("error"):
            return {"city": city, "error": d["error"]}
        c = d["choices"][0]; m = c.get("message", {})
        tcs = m.get("tool_calls") or []
        content = m.get("content") or ""
        if tcs:
            calls += len(tcs)
            messages.append({"role": "assistant", "content": content, "tool_calls": tcs})
            for tc in tcs:
                args = json.loads(tc["function"]["arguments"] or "{}")
                res = run_tool(tc["function"]["name"], args, temp)
                messages.append({"role": "tool", "tool_call_id": tc.get("id", "t"), "content": json.dumps(res)})
            continue
        if not content.strip():
            stall = True; break
        final = content; completed = True; break
    correct = completed and (str(temp) in final and str(expected_f) in final)
    return {"city": city, "calls": calls, "stall": stall, "completed": completed,
            "correct": correct, "final": final[:120]}

def main():
    results = []
    for i, (city, temp) in enumerate(list(CITY_TEMP.items()), 1):
        t0 = time.time()
        r = one_run(city, temp)
        r["secs"] = round(time.time() - t0, 1)
        results.append(r)
        flag = "OK" if r.get("correct") else ("STALL" if r.get("stall") else "CHECK")
        print(f"[{i}/{len(CITY_TEMP)}] {city:8} {flag:5} calls={r.get('calls')} "
              f"correct={r.get('correct')} ({r['secs']}s)  {r.get('final','')[:80]}", flush=True)
    n = len(results)
    completed = sum(1 for r in results if r.get("completed"))
    correct = sum(1 for r in results if r.get("correct"))
    stalls = sum(1 for r in results if r.get("stall"))
    errs = sum(1 for r in results if r.get("error"))
    print(f"\n=== G2 summary over {n} runs ===")
    print(f"completed: {completed}/{n} | correct: {correct}/{n} | SILENT STALLS: {stalls} | api errors: {errs}")
    print(f"pass (>=9/10 complete & 0 stalls equiv): {'YES' if stalls==0 and completed==n else 'REVIEW'}")

if __name__ == "__main__":
    main()
