"""An OpenAI-compatible server for Dory 2.0 on the Intel Arc engine (kindi/arc/dory2.py): the endpoints and /health fields the Kindi
monitor and clients read, one conversation on the card.

  python3 -m kindi.arc.doryserve --model MODEL.gguf [--host 127.0.0.1] [--port 8116] [--ctx 32768] [--loops 2]

  GET  /health               kindi version, model, device, ctx, loops, stats, busy / last request (the monitor's fields)
  GET  /v1/models
  POST /v1/chat/completions  messages, max_tokens, temperature, top_p, top_k, seed, stop, stream, tools (rendered, replies not parsed),
                             num_loops (1 .. 4: the loop count of this request; the card's state is rebuilt when it changes),
                             chat_template_kwargs.enable_thinking (default true: the reply's reasoning arrives as reasoning_content)

The prompt is reused when the new request extends everything the card has read (the state is recurrent: only an exact extension of the
processed tokens can continue). Defaults follow the model card: temperature 1.0, top_p 0.95, 2 loops.

Copyright (c) 2026 Amir Husain. SPDX-License-Identifier: AGPL-3.0-only. See LICENSE and COMMERCIAL-LICENSE.md.
"""
import argparse
import codecs
import json
import os
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from kindi import __version__
from kindi.dory2_tokenizer import Dory2Tokenizer
from kindi.gguf import GGUF

THINK_END = "</think>"


class Backend(object):
    def __init__(self, path, ctx, loops, name, log=print):
        from kindi.arc.dory2 import Dory2
        self.name, self.path, self.log = name, path, log
        g = GGUF(path)
        self.tok = Dory2Tokenizer(g.kv)
        self.template = g.kv.get("tokenizer.chat_template", "")
        self.eos = self.tok.eos
        self.eng = Dory2(path, ctx=ctx, loops=loops, log=log)
        self.ctx, self.loops = ctx, loops
        self.default_loops = loops
        self.done = []                       # the token ids the card has read
        self.lock = threading.Lock()         # one request on the card at a time
        self.t0 = time.time()
        self.stats = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
        self.busy = None
        self.last = None
        try:
            from kindi import cards
            self.device = cards.INTEL_NAMES.get(self.eng.dev.device_id, (self.eng.dev.name,))[0]
        except Exception:
            self.device = "Intel Arc (Level Zero)"

    # ---------------------------------------------------------------- prompt
    def render(self, messages, tools, enable_thinking):
        import jinja2
        env = jinja2.Environment(loader=jinja2.BaseLoader())

        def fail(m):
            raise ValueError(m)
        env.globals["raise_exception"] = fail
        return env.from_string(self.template).render(messages=messages, tools=tools or [], add_generation_prompt=True,
                                                     enable_thinking=enable_thinking, bos_token="", eos_token="")

    # ---------------------------------------------------------------- sampling
    @staticmethod
    def sample(lg, temp, top_p, top_k, rng):
        if temp <= 0:
            return int(lg.argmax())
        x = lg.astype(np.float64) / temp
        if top_k and 0 < top_k < len(x):
            kth = np.partition(x, -top_k)[-top_k]
            x = np.where(x < kth, -np.inf, x)
        x = np.exp(x - x.max())
        p = x / x.sum()
        if top_p < 1.0:
            o = np.argsort(-p)
            cs = np.cumsum(p[o])
            cut = int(np.searchsorted(cs, top_p)) + 1
            keep = o[:cut]
            q = np.zeros_like(p)
            q[keep] = p[keep]
            p = q / q.sum()
        return int(rng.choice(len(p), p=p))

    # ---------------------------------------------------------------- generation
    def generate(self, ids, max_new, loops, temp, top_p, top_k, seed, on_token):
        """read ids, then sample up to max_new tokens (on_token(id) -> False stops); returns (generated ids, finish, reused, timings)"""
        e = self.eng
        if loops != e.loops:
            e.reset(loops)
            self.done = []
        n = len(self.done)
        if n and len(ids) > n and ids[:n] == self.done:
            new = ids[n:]
        else:
            e.reset()
            self.done, n, new = [], 0, ids
        self.busy = {"phase": "prompt", "prompt_tokens": len(ids), "reused": n, "generated": 0, "t0": time.time(), "read": 0}
        t0 = time.time()
        lg = e.forward(new, logits="last", progress=lambda k: self.busy.update(read=k))[-1]
        self.done += new
        t_pf = time.time() - t0
        rng = np.random.default_rng(seed)
        out, finish = [], "length"
        self.busy["phase"] = "generating"
        t1 = time.time()
        for _ in range(max_new):
            if len(self.done) >= self.ctx:
                finish = "length"
                break
            tok = self.sample(lg, temp, top_p, top_k, rng)
            if tok == self.eos:
                finish = "stop"
                break
            out.append(tok)
            self.busy["generated"] = len(out)
            if on_token(tok) is False:
                finish = "stop"
                break
            lg = e.forward([tok], logits="last")[-1]
            self.done.append(tok)
        return out, finish, n, (t_pf, time.time() - t1, len(new))


def _split_think(buf, in_think, final):
    """(reasoning text, content text, in_think, rest): pieces of buf that are safe to emit"""
    reasoning = content = ""
    while buf:
        if in_think:
            i = buf.find(THINK_END)
            if i >= 0:
                reasoning += buf[:i]
                buf = buf[i + len(THINK_END):]
                in_think = False
                continue
            hold = 0 if final else max((k for k in range(1, len(THINK_END)) if buf.endswith(THINK_END[:k])), default=0)
            reasoning += buf[:len(buf) - hold]
            buf = buf[len(buf) - hold:]
            break
        content += buf
        buf = ""
    return reasoning, content, in_think, buf


class Handler(BaseHTTPRequestHandler):
    server_version = "kindi-dory2"
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        B = self.server.B
        if self.path.startswith("/health"):
            h = {"status": "ok", "kindi": __version__, "backend": "kindi_arc_dory2", "model": B.name, "device": B.device,
                 "ctx": B.ctx, "loops": B.eng.loops, "uptime_s": round(time.time() - B.t0, 1),
                 "stats": B.stats, "pos": len(B.done)}
            b = B.busy
            if b:
                h["busy"] = {"phase": b["phase"], "prompt_tokens": b["prompt_tokens"], "reused": b["reused"],
                             "generated": b["generated"], "elapsed_s": round(time.time() - b["t0"], 2),
                             "prompt_read": "%d/%d" % (b["read"] + b["reused"], b["prompt_tokens"])}
            if B.last:
                h["last"] = B.last
            return self._send(200, h)
        if self.path.startswith("/v1/models"):
            return self._send(200, {"object": "list", "data": [{"id": B.name, "object": "model", "created": int(B.t0),
                                                                 "owned_by": "kindi"}]})
        self._send(404, {"error": {"message": "not found", "type": "not_found"}})

    def do_POST(self):
        B = self.server.B
        if not self.path.startswith("/v1/chat/completions"):
            return self._send(404, {"error": {"message": "not found", "type": "not_found"}})
        try:
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            msgs = req["messages"]
        except Exception as ex:
            return self._send(400, {"error": {"message": "bad request: %s" % ex, "type": "invalid_request_error"}})
        kw = req.get("chat_template_kwargs") or {}
        think = bool(kw.get("enable_thinking", True))
        loops = int(req.get("num_loops", req.get("loops", B.default_loops)))
        if not 1 <= loops <= 4:
            return self._send(400, {"error": {"message": "num_loops must be 1 .. 4", "type": "invalid_request_error"}})
        try:
            text = B.render(msgs, req.get("tools"), think)
        except Exception as ex:
            return self._send(400, {"error": {"message": "chat template: %s" % ex, "type": "invalid_request_error"}})
        ids = B.tok.encode(text)
        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or 16384)
        if len(ids) + 1 > B.ctx:
            return self._send(400, {"error": {"message": "prompt of %d tokens exceeds the context %d" % (len(ids), B.ctx),
                                              "type": "invalid_request_error"}})
        max_new = min(max_new, B.ctx - len(ids))
        stop = req.get("stop") or []
        stop = [stop] if isinstance(stop, str) else list(stop)
        temp = float(req.get("temperature", 1.0))
        top_p = float(req.get("top_p", 0.95))
        top_k = int(req.get("top_k", 0) or 0)
        seed = req.get("seed")
        stream = bool(req.get("stream"))
        rid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

        def chunk(delta, finish=None, usage=None):
            c = {"id": rid, "object": "chat.completion.chunk", "created": created, "model": B.name,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                c["usage"] = usage
            return ("data: " + json.dumps(c) + "\n\n").encode()

        with B.lock:
            B.stats["requests"] += 1
            dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
            state = {"in_think": think, "pending": "", "reasoning": "", "content": "", "stopped": False, "first": True}
            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self._chunk_write(chunk({"role": "assistant", "content": ""}))

            def flush(final=False, data=b""):
                """decode what is complete, split reasoning / content, apply stop strings, emit"""
                buf = state["pending"] + dec.decode(data, final)
                r, c, state["in_think"], state["pending"] = _split_think(buf, state["in_think"], final)
                if c and state["first"] and not state["content"]:
                    c = c.lstrip("\n")
                if c:
                    state["first"] = False
                full = state["content"] + c
                for s in stop:
                    i = full.find(s)
                    if i >= 0:
                        c = c[:max(0, i - len(state["content"]))]
                        state["stopped"] = True
                        break
                state["reasoning"] += r
                state["content"] += c
                if stream:
                    if r:
                        self._chunk_write(chunk({"reasoning_content": r}))
                    if c:
                        self._chunk_write(chunk({"content": c}))

            def on_token(tok):
                flush(False, B.tok.decode_bytes(tok))
                return not state["stopped"]

            try:
                out, finish, reused, (t_pf, t_gen, n_new) = B.generate(ids, max_new, loops, temp, top_p, top_k, seed, on_token)
                flush(final=True)
            except Exception as ex:
                B.busy = None
                B.done = []
                if stream:
                    self._chunk_write(("data: " + json.dumps({"error": {"message": str(ex)}}) + "\n\n").encode())
                    self._chunk_write(b"")
                    return
                return self._send(500, {"error": {"message": str(ex), "type": "server_error"}})
            if state["stopped"]:
                finish = "stop"
            B.busy = None
            B.stats["prompt_tokens"] += len(ids)
            B.stats["completion_tokens"] += len(out)
            B.stats["cached_tokens"] += reused
            B.last = {"finished": time.time(), "prompt_tokens": len(ids), "prompt_new": n_new, "tokens": len(out),
                      "prompt_tps": round(n_new / t_pf, 2) if t_pf > 0 else 0, "write_tps": round(len(out) / t_gen, 2) if t_gen > 0 else 0,
                      "loops": loops}
            usage = {"prompt_tokens": len(ids), "completion_tokens": len(out), "total_tokens": len(ids) + len(out),
                     "prompt_tokens_details": {"cached_tokens": reused}}
            if stream:
                self._chunk_write(chunk({}, finish, usage))
                self._chunk_write(b"data: [DONE]\n\n")
                self._chunk_write(b"")
                return
        msg = {"role": "assistant", "content": state["content"]}
        if think or state["reasoning"]:
            msg["reasoning_content"] = state["reasoning"]
        self._send(200, {"id": rid, "object": "chat.completion", "created": created, "model": B.name,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})

    def _chunk_write(self, b):
        self.wfile.write(("%x\r\n" % len(b)).encode() + b + b"\r\n")
        self.wfile.flush()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("KINDI_DORY_MODEL"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8116)
    ap.add_argument("--ctx", type=int, default=int(os.environ.get("KINDI_CTX", "32768")))
    ap.add_argument("--loops", type=int, default=int(os.environ.get("KINDI_DORY_LOOPS", "2")))
    ap.add_argument("--name", default="dory2-4b")
    a = ap.parse_args(argv)
    if not a.model:
        sys.exit("--model (or KINDI_DORY_MODEL) is required")
    B = Backend(a.model, a.ctx, a.loops, a.name)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    srv.B = B
    print("doryserve: %s on http://%s:%d (ctx %d, %d loops)" % (a.name, a.host, a.port, a.ctx, a.loops), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
