"""kindi.dory2_tokenizer against the HF tokenizers library (tokenizer_compat.json) on mixed text; also GGUF vs HF files.
  python -I tools/dory2_tok_test.py MODEL.gguf HF_DIR"""
import os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tokenizers import Tokenizer
from kindi.gguf import GGUF
from kindi.dory2_tokenizer import Dory2Tokenizer

g = GGUF(sys.argv[1])
# the tensor-less reader keeps only scalar kv; the arrays are in g.kv too
T = Dory2Tokenizer(g.kv)
H = Tokenizer.from_file(os.path.join(sys.argv[2], "tokenizer_compat.json"))
texts = ["Hello, world!", "  leading and trailing  ", "def f(x):\n    return x**2  # comment\n\n\n", "1234567890 3.14159 -42",
         "Café naïve résumé über straße", "日本語のテキスト、中国语文本，한국어", "emoji 😀🚀 and ZWJ 👨‍👩‍👧", "CamelCaseWordsAndHTTPServerIDs snake_case_words",
         "<|im_start|>user\nWhat is 17*23?<|im_end|>\n<|im_start|>assistant\n<think>\n", "tabs\tand\r\nwindows newlines\r\n\r\n", "a  b   c    d", "'s 't 're 've 'm 'll 'd it's I'll",
         "path/to/file.py:123: error: unexpected  token", "x" * 50 + " " + "Ωμέγα ΑΒΓ αβγ", "\u0301combining marks e\u0301 a\u0308", "$$ ## ** __ -- == // \\\\", "  \n  \n x"]
random.seed(1)
al = "abcXYZ019 \n\t.,;:!?'\"()[]{}<>/\\-_+=*&^%$#@~|éüßΩ日😀\u0301"
texts += ["".join(random.choice(al) for _ in range(random.randint(1, 60))) for _ in range(400)]
bad = 0
for t in texts:
    a, b = T.encode(t), H.encode(t, add_special_tokens=False).ids
    if a != b:
        bad += 1
        if bad <= 5:
            print("MISMATCH", repr(t[:80]), a[:20], b[:20])
    if T.decode(a) != t:
        bad += 1
        print("ROUNDTRIP", repr(t[:60]), repr(T.decode(a)[:60]))
print("%d texts, %d mismatches" % (len(texts), bad))
sys.exit(1 if bad else 0)
