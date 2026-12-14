import sys, struct, urllib.request, collections, re
url = sys.argv[1]
def get(n):
    r = urllib.request.Request(url, headers={"Range": "bytes=0-%d" % (n - 1)})
    return urllib.request.urlopen(r, timeout=60).read()
N = 12 * 1024 * 1024
b = get(N); o = 0
def rd(fmt):
    global o
    v = struct.unpack_from("<" + fmt, b, o); o += struct.calcsize("<" + fmt); return v[0] if len(v) == 1 else v
def rs():
    global o
    n = rd("Q"); s = b[o:o+n].decode(errors="replace"); o += n; return s
def rv(t):
    sz = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    if t in sz: return rd(sz[t])
    if t == 8: return rs()
    if t == 9:
        et = rd("I"); n = rd("Q"); return [rv(et) for _ in range(n)]
    raise ValueError(t)
assert b[:4] == b"GGUF"; o = 4
ver = rd("I"); nt = rd("Q"); nk = rd("Q")
for _ in range(nk):
    k = rs(); t = rd("I"); v = rv(t)
TY = {0:"F32",1:"F16",2:"Q4_0",3:"Q4_1",6:"Q5_0",7:"Q5_1",8:"Q8_0",10:"Q2_K",11:"Q3_K",12:"Q4_K",13:"Q5_K",14:"Q6_K",16:"IQ2_XXS",17:"IQ2_XS",18:"IQ3_XXS",19:"IQ1_S",20:"IQ4_NL",21:"IQ3_S",22:"IQ2_S",23:"IQ4_XS",29:"IQ1_M",30:"BF16",39:"MXFP4",40:"NVFP4"}
cnt = collections.defaultdict(collections.Counter)
for _ in range(nt):
    name = rs(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]; ty = rd("I"); off = rd("Q")
    kind = re.sub(r"blk\.\d+\.", "", name)
    cnt[kind][TY.get(ty, ty)] += 1
for k, c in sorted(cnt.items()):
    if "exps" in k or k in ("token_embd.weight", "output.weight") or "attn_q.weight" in k or "ffn_" in k:
        print("%-34s %s" % (k, dict(c)))
