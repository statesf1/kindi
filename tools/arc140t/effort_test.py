"""Cline-like file-creation turn at several reasoning_effort levels (per request, no restart).

Usage: python tools/arc140t/effort_test.py [--url http://127.0.0.1:8115/v1] [--efforts default,0.7,0.4,0.2,0.1]
       [--rules FILE] [--max-tokens 8192] [--task "..."]

The tool schema approximates Cline 4.1.x's editor tool (create / insert_line / str_replace, 6,000-char cap on text
arguments, cline/cline issue 13263). Reports per effort: completion tokens, thinking chars, tool name, argument
size, whether the call stayed under the cap, wall time. Greedy (temperature 0).
"""
import argparse
import json
import os
import time
import urllib.request

EDITOR = {"type": "function", "function": {
    "name": "editor",
    "description": ("Create or edit a file. Text arguments (file_text, new_text, old_text) over 6000 characters are "
                    "rejected. command=create writes a new file; command=insert_line inserts new_text after "
                    "insert_line (0 = top); command=str_replace replaces old_text with new_text."),
    "parameters": {"type": "object", "properties": {
        "command": {"type": "string", "enum": ["create", "insert_line", "str_replace", "view"]},
        "path": {"type": "string"},
        "file_text": {"type": "string"}, "new_text": {"type": "string"}, "old_text": {"type": "string"},
        "insert_line": {"type": "integer"}},
        "required": ["command", "path"]}}}

DEFAULT_RULES = """You are a coding agent. Use the editor tool for all file changes.
The editor tool rejects text arguments over 6,000 characters. Keep every call under 4,500 characters.
Do not discuss this limit. Create the file with the first chunk, then append further chunks with insert_line.
Reply with the tool call only; no analysis before it."""

TASK = ("Create index.html: a single-page todo app (add, complete, delete, filter all/active/done, persist in "
        "localStorage) with a clean responsive design, about 12,000 characters in total. Start now.")


def call(url, body):
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json", "Authorization": "Bearer x"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    return r, time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8115/v1")
    ap.add_argument("--efforts", default="default,0.7,0.4,0.2,0.1")
    ap.add_argument("--rules")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--out", default="effort_out")
    ap.add_argument("--max-tokens", type=int, default=8192)
    a = ap.parse_args()
    rules = open(a.rules, encoding="utf-8").read() if a.rules else DEFAULT_RULES
    models = json.load(urllib.request.urlopen(a.url + "/models"))
    model = models["data"][0]["id"]
    print("model", model)
    print("%-8s %6s %8s %-10s %8s %-6s %6s" % ("effort", "tokens", "think_ch", "tool", "arg_ch", "<6000", "sec"))
    for e in a.efforts.split(","):
        body = {"model": model, "temperature": 0, "max_tokens": a.max_tokens, "tools": [EDITOR],
                "messages": [{"role": "system", "content": rules}, {"role": "user", "content": a.task}]}
        if e != "default":
            body["reasoning_effort"] = float(e)
        r, dt = call(a.url, body)
        os.makedirs(a.out, exist_ok=True)
        json.dump(r, open(os.path.join(a.out, "effort_%s.json" % e), "w"), indent=1)
        m = r["choices"][0]["message"]
        think = m.get("reasoning_content") or ""
        tc = (m.get("tool_calls") or [None])[0]
        name, n = "-", 0
        if tc:
            name = tc["function"]["name"]
            args = tc["function"]["arguments"]
            args = json.loads(args) if isinstance(args, str) else args
            n = max([len(str(v)) for k, v in args.items() if k in ("file_text", "new_text", "old_text")] or [0])
        print("%-8s %6d %8d %-10s %8d %-6s %6.0f  finish=%s" % (
            e, r["usage"]["completion_tokens"], len(think), name, n, "ok" if 0 < n < 6000 else "NO", dt,
            r["choices"][0]["finish_reason"]), flush=True)


if __name__ == "__main__":
    main()
