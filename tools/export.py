import json
import struct
import numpy as np
from safetensors import safe_open
SRC = "data/hf_gpt2/model.safetensors"
CFG = "data/hf_gpt2/config.json"
OUT = "data/gpt2.bin"
ALIGN = 64
def pad(n):
    return (n + ALIGN - 1) // ALIGN * ALIGN

cfg = json.load(open(CFG))
with safe_open(SRC, framework="np") as f:
    names = [n for n in sorted(f.keys()) if not n.endswith(".attn.bias")]
    shapes = {n: f.get_slice(n).get_shape() for n in names}
    header_size = 4 + 4 + 5 * 4 + 4
    for n in names:
        header_size += 4 + len(n.encode()) + 4 + 4 * len(shapes[n]) + 8 + 8
    offset = pad(header_size)
    entries = []
    for n in names:
        count = 1
        for d in shapes[n]:
            count *= d
        nbytes = count * 4
        entries.append((n, shapes[n], offset, nbytes))
        offset += pad(nbytes)
    with open(OUT, "wb") as out:
        out.write(b"MGPT")
        out.write(struct.pack("<I", 1))
        out.write(struct.pack("<5I", cfg["n_layer"], cfg["n_embd"], cfg["n_head"],
                              cfg["n_positions"], cfg["vocab_size"]))
        out.write(struct.pack("<I", len(entries)))
        for n, shape, off, nbytes in entries:
            nb = n.encode()
            out.write(struct.pack("<I", len(nb)))
            out.write(nb)
            out.write(struct.pack("<I", len(shape)))
            out.write(struct.pack("<%dI" % len(shape), *shape))
            out.write(struct.pack("<QQ", off, nbytes))
        out.write(b"\0" * (pad(header_size) - header_size))
        for n, shape, off, nbytes in entries:
            arr = np.ascontiguousarray(f.get_tensor(n), dtype="<f4")
            assert out.tell() == off
            out.write(arr.tobytes())
            out.write(b"\0" * (pad(nbytes) - nbytes))
print(len(entries), "tensors,", offset, "bytes written to", OUT)