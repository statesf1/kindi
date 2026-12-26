"""Smoke test of kindi.arc.doryserve against a running server: /health, /v1/models, a chat (thinking off and on), a stream, prefix reuse,
num_loops. python3 -m kindi.arc.doryserve_test [http://127.0.0.1:8116]"""
import json
import sys
import time
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8116"


def call(path, body=None, stream=False):
    req = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=600)
    if not stream:
        return json.loads(r.read())
    out = []
    for line in r:
        line = line.decode().strip()
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name, info, flush=True)


h = call("/health")
check("health", h.get("kindi") and h.get("model"), json.dumps({k: h[k] for k in ("kindi", "model", "device", "ctx", "loops")}))
m = call("/v1/models")
check("models", m["data"][0]["owned_by"] == "kindi", m["data"][0]["id"])
msgs = [{"role": "user", "content": "What is 17*23? Answer briefly."}]
t = time.time()
r = call("/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
c = r["choices"][0]["message"]["content"]
check("chat no-think", "391" in c, repr(c) + " %.1fs usage=%s" % (time.time() - t, r["usage"]))
msgs2 = msgs + [{"role": "assistant", "content": c}, {"role": "user", "content": "And 19*21? Briefly."}]
r = call("/v1/chat/completions", {"messages": msgs2, "temperature": 0, "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
check("chat turn 2", "399" in r["choices"][0]["message"]["content"], repr(r["choices"][0]["message"]["content"]) + " cached=%s" %
      r["usage"]["prompt_tokens_details"]["cached_tokens"])
ch = call("/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 24, "stream": True,
                                   "chat_template_kwargs": {"enable_thinking": False}}, stream=True)
text = "".join(x["choices"][0]["delta"].get("content", "") for x in ch if x["choices"])
check("stream", "391" in text and ch[-1]["choices"][0]["finish_reason"] in ("stop", "length"), repr(text))
r = call("/v1/chat/completions", {"messages": [{"role": "user", "content": "What is 2+2? One word."}], "temperature": 0, "max_tokens": 160})
mm = r["choices"][0]["message"]
check("thinking", mm.get("reasoning_content") and ("4" in mm["content"] or r["choices"][0]["finish_reason"] == "length"), "reasoning %d chars, content %r" % (len(mm.get("reasoning_content", "")), mm["content"][:60]))
r = call("/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 24, "num_loops": 4, "chat_template_kwargs": {"enable_thinking": False}})
check("num_loops=4", "391" in r["choices"][0]["message"]["content"], repr(r["choices"][0]["message"]["content"]))
h = call("/health")
check("health stats", h["stats"]["requests"] >= 5 and h["loops"] == 4, json.dumps(h["stats"]) + " last=" + json.dumps(h.get("last")))
sys.exit(0 if ok else 1)
