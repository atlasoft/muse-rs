"""Send prompts (a .jsonl of {id, text, n, effort?}) to a local muse server started with MUSE_FEAT_DUMP=DIR;
the server writes the drafter training dumps. gen.py prompts.jsonl done.log max_chars max_prompts"""
import sys, json, time, urllib.request
src, log, maxlen, limit = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
rows = [json.loads(l) for l in open(src)]
rows = [r for r in rows if r["n"] <= maxlen]
rows = (rows if "lang" in rows[0] else sorted(rows, key=lambda r: r["n"]))[:limit]
done = set()
try: done = {json.loads(l)["id"] for l in open(log)}
except FileNotFoundError: pass
print(len(rows), "prompts,", len(done), "already done", flush=True)
for i, r in enumerate(rows):
    if r["id"] in done: continue
    req = {"model": "muse-glimmer-1.5", "messages": [{"role": "user", "content": r["text"]}], "max_tokens": 1500, "temperature": 0, "muse_dump": True}
    # every other prompt with visible reasoning, as agent sessions have
    if (r["effort"] if "effort" in r else ("high" if i % 2 else None)): req["reasoning_effort"] = "high"
    body = json.dumps(req).encode()
    t = time.time()
    try:
        o = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8091/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=1800))
        u = o.get("usage", {}); m = o["choices"][0]["message"]
        rec = {"id": r["id"], "s": round(time.time() - t, 1), "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "chars": len(m.get("content") or ""), "think": len(m.get("reasoning_content") or ""), "effort": req.get("reasoning_effort")}
    except Exception as e:
        rec = {"id": r["id"], "error": str(e)[:200]}
    open(log, "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
