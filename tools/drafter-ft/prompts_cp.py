"""Cross-language edit prompts from CommitPackFT (bigcode/commitpackft, data/<lang>/data.jsonl saved as
cpack/<lang>.jsonl in the current directory): the largest files of each language, three request styles."""
import json, random
Q = {"rust": 400, "typescript": 200, "javascript": 150, "python": 150, "go": 150, "c": 80, "c++": 80, "java": 80, "shell": 50, "sql": 30, "toml": 30, "kotlin": 40, "swift": 40, "c#": 40}
STYLE = [
    ("Apply this change to `{f}` and return the complete updated file in one code block.\n\nChange: {m}\n\n```\n{o}\n```", None),
    ("Here is `{f}`:\n\n```\n{o}\n```\n\n{m}\n\nReply with a unified diff only.", None),
    ("I need this done in `{f}`: {m}\n\nCurrent contents:\n\n```\n{o}\n```\n\nExplain briefly what has to change and why, then give the full new file.", "high"),
]
rng = random.Random(3); out = []
for lang, n in Q.items():
    rows = [json.loads(l) for l in open(f"cpack/{lang}.jsonl")]
    rows = [r for r in rows if 300 <= len(r["old_contents"]) and len(r["subject"]) >= 12]
    rows.sort(key=lambda r: -len(r["old_contents"])); rows = rows[:n * 2]; rng.shuffle(rows)
    for i, r in enumerate(rows[:n]):
        t, eff = STYLE[i % 3]
        out.append({"id": f"{lang}-{r['commit'][:10]}", "text": t.format(f=r["old_file"], m=r["message"].strip(), o=r["old_contents"]), "n": len(r["old_contents"]), "effort": eff, "lang": lang})
rng.shuffle(out)
with open("cpack/prompts.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r) + "\n")
print(len(out), "prompts; chars", sum(r["n"] for r in out) // len(out), "average")
