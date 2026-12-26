"""Tokenizer for Dory 2.0 GGUF files (tokenizer.ggml.model "gpt2", pre-tokenizer "dory2"): the Nemotron-style split of the
model's tokenizer.json (no `regex` dependency, reproduced by hand):

    [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+
  | [^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*
  | \\p{N} | ' '?[^\\s\\p{L}\\p{N}]+[\\r\\n/]* | \\s*[\\r\\n]+ | \\s+(?!\\S) | \\s+

then byte-level BPE with the GGUF merges. Text is first split on the control and added tokens (types 3 and 4).
"""
import re
import unicodedata

from .tokenizer import _B2U, bpe, gpt2_bytes

_WS = set("\t\n\x0b\x0c\r \x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
          "\u2028\u2029\u202f\u205f\u3000")
_CAT = {}


def _cat(ch):
    c = _CAT.get(ch)
    if c is None:
        c = unicodedata.category(ch)
        _CAT[ch] = c
    return c


def _up(ch):        # [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    c = _cat(ch)
    return c in ("Lu", "Lt", "Lm", "Lo") or c[0] == "M"


def _lo(ch):        # [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    c = _cat(ch)
    return c in ("Ll", "Lm", "Lo") or c[0] == "M"


def _pre(ch):       # [^\r\n\p{L}\p{N}]
    return ch not in "\r\n" and _cat(ch)[0] not in ("L", "N")


def _other(ch):     # [^\s\p{L}\p{N}]
    return ch not in _WS and _cat(ch)[0] not in ("L", "N")


def _alt1(text, j):     # UP* LO+ (backtracking on the UP run: classes overlap on Lm, Lo, M)
    n = len(text)
    u = j
    while u < n and _up(text[u]):
        u += 1
    for b in range(u, j - 1, -1):
        if b < n and _lo(text[b]):
            e = b + 1
            while e < n and _lo(text[e]):
                e += 1
            return e
    return -1


def _alt2(text, j):     # UP+ LO*
    n = len(text)
    u = j
    while u < n and _up(text[u]):
        u += 1
    if u == j:
        return -1
    while u < n and _lo(text[u]):
        u += 1
    return u


def pretoken(text):
    out = []
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        starts = (i + 1, i) if _pre(c) else (i,)
        e = -1
        for alt in (_alt1, _alt2):
            for j in starts:
                e = alt(text, j)
                if e > 0:
                    break
            if e > 0:
                break
        if e > 0:
            out.append(text[i:e])
            i = e
            continue
        if _cat(c)[0] == "N":                                   # \p{N}
            out.append(c)
            i += 1
            continue
        j = i + 1 if (c == " " and i + 1 < n and _other(text[i + 1])) else i     # ' '?[^\s\p{L}\p{N}]+[\r\n/]*
        if j < n and _other(text[j]):
            k = j
            while k < n and _other(text[k]):
                k += 1
            while k < n and text[k] in "\r\n/":
                k += 1
            out.append(text[i:k])
            i = k
            continue
        if c in _WS:                                            # \s*[\r\n]+ | \s+(?!\S) | \s+
            k = i
            while k < n and text[k] in _WS:
                k += 1
            last = -1
            for q in range(i, k):
                if text[q] in "\r\n":
                    last = q
            if last >= 0:
                e = last + 1
            elif k == n:
                e = k
            elif k - 1 > i:
                e = k - 1
            else:
                e = k
            out.append(text[i:e])
            i = e
            continue
        out.append(c)
        i += 1
    return out


class Dory2Tokenizer(object):
    def __init__(self, kv):
        self.vocab = kv["tokenizer.ggml.tokens"]
        self.types = kv["tokenizer.ggml.token_type"]
        self.sid = {s: i for i, s in enumerate(self.vocab)}
        self.ranks = {}
        for r, m in enumerate(kv["tokenizer.ggml.merges"]):
            a, _, b = m.partition(" ")
            self.ranks[(a, b)] = r
        self.bos = int(kv.get("tokenizer.ggml.bos_token_id", 1))
        self.eos = int(kv.get("tokenizer.ggml.eos_token_id", 11))
        self.special = set(i for i, t in enumerate(self.types) if t != 1)
        sp = [self.vocab[i] for i in self.special]
        self.split_re = re.compile("(" + "|".join(re.escape(s) for s in sorted(sp, key=len, reverse=True)) + ")") if sp else None
        self.u2b = {v: k for k, v in _B2U.items()}
        self.cache = {}

    def encode(self, text, special=True):
        out = []
        parts = self.split_re.split(text) if (special and self.split_re is not None) else [text]
        for k, part in enumerate(parts):
            if not part:
                continue
            if special and self.split_re is not None and (k % 2):
                out.append(self.sid[part])
                continue
            for w in pretoken(part):
                ids = self.cache.get(w)
                if ids is None:
                    ids = [self.sid[p] for p in bpe(gpt2_bytes(w), self.ranks)]
                    if len(self.cache) < 200000:
                        self.cache[w] = ids
                out.extend(ids)
        return out

    def decode_bytes(self, i):
        if i < 0 or i >= len(self.vocab):
            return b""
        s = self.vocab[i]
        if i in self.special:
            return s.encode("utf-8")
        if all(ch in self.u2b for ch in s):
            return bytes(self.u2b[ch] for ch in s)
        return s.encode("utf-8")

    def decode(self, ids):
        return b"".join(self.decode_bytes(i) for i in ids).decode("utf-8", errors="replace")
