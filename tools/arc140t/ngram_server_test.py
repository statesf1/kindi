"""n-gram speculation through the server: a code-edit prompt (the reply copies most of the file), greedy with speculation,
greedy without (repeat_penalty 1.001 turns it off), and sampled (off). Prints tok/s from the server's timing.

python3 tools/arc140t/ngram_server_test.py [http://127.0.0.1:8115]
"""
import json
import sys
import urllib.request

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8115") + "/v1/chat/completions"
SRC = "\n".join(
    "def compute_total_%d(items, tax_rate=0.%02d):\n    subtotal = sum(i['price'] * i['qty'] for i in items)\n"
    "    return round(subtotal * (1 + tax_rate), 2)\n" % (n, n + 3) for n in range(1, 13))
PROMPT = ("Here is a Python file:\n\n```python\n" + SRC + "```\n\nRename every function from compute_total_N to "
          "calc_total_N and reply with the complete updated file only, in one code block.")


def ask(**kw):
    body = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 700,
            "reasoning_effort": "low"}
    body.update(kw)
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=900))
    m = r["choices"][0]["message"]
    return (m.get("content") or ""), r.get("timing") or {}, r["usage"]


out = {}
for name, kw in (("greedy + speculation", {"temperature": 0}),
                 ("greedy, speculation off (repeat_penalty 1.001)", {"temperature": 0, "repeat_penalty": 1.001}),
                 ("sampled (temperature 0.7)", {"temperature": 0.7}),
                 ("greedy + speculation, again", {"temperature": 0})):
    text, tm, us = ask(**kw)
    out[name] = text
    print("%-50s %s tokens, %s tok/s, %s s" % (name, us["completion_tokens"], tm.get("gen_tok_s"), tm.get("gen_s")), flush=True)
a, b = out["greedy + speculation"], out["greedy, speculation off (repeat_penalty 1.001)"]
print("speculation vs off, same text:", a == b, "(first difference at char %d)" % next(
    (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))) if a != b else "")
print("reply starts:", a[:120].replace("\n", " | "))
