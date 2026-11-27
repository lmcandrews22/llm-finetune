"""Peek inside a GGUF model file: list its weight tables and print some real numbers.

Usage: python3 scripts/peek_model.py ~/.ollama/models/blobs/<biggest file>
"""
import struct, sys, math

path = sys.argv[1]
f = open(path, "rb")
def rd(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
def rstr(): return f.read(rd("Q")).decode("utf-8", "replace")
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def rval(t):
    if t == 8: return rstr()
    if t == 9:
        it, n = rd("I"), rd("Q")
        return [rval(it) for _ in range(n)]
    return rd(SCALAR[t])

assert f.read(4) == b"GGUF"
version, n_tensors, n_kv = rd("I"), rd("Q"), rd("Q")
meta = {}
for _ in range(n_kv):
    k = rstr(); meta[k] = rval(rd("I"))
TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}
tensors = []
for _ in range(n_tensors):
    name = rstr(); nd = rd("I"); dims = [rd("Q") for _ in range(nd)]
    tensors.append((name, dims, rd("I"), rd("Q")))
align = meta.get("general.alignment", 32)
data_start = (f.tell() + align - 1) // align * align

total = sum(math.prod(d) for _, d, _, _ in tensors)
print(f"{n_tensors} weight tables, {total:,} numbers in total\n")
print("First weight tables (layer 0 of 28):")
for name, dims, t, _ in tensors:
    if name.startswith("token_embd") or name.startswith("blk.0."):
        print(f"  {name:28} shape {' x '.join(map(str, dims)):14} stored as {TYPES.get(t, t)}")

vocab = meta.get("tokenizer.ggml.tokens", [])
print(f"\nVocabulary: {len(vocab):,} word-pieces. A few of them:")
for i in [785, 9124, 20142, 60009, 110000]:
    print(f"  #{i}: {vocab[i]!r}")

for name, dims, t, off in tensors:
    if name == "blk.0.attn_q.bias" and t == 0:
        f.seek(data_start + off)
        vals = struct.unpack(f"<{dims[0]}f", f.read(4 * dims[0]))
        print(f"\nReal numbers from '{name}' ({dims[0]} of them), first 10:")
        print("  [" + ", ".join(f"{v:+.4f}" for v in vals[:10]) + ", ...]")
