from safetensors import safe_open
path = "data/hf_gpt2/model.safetensors"
total = 0
mask_total = 0
with safe_open(path, framework="np") as f:
    for name in sorted(f.keys()):
        sl = f.get_slice(name)
        shape = sl.get_shape()
        dtype = sl.get_dtype()
        n = 1
        for d in shape:
            n *= d
        tag = ""
        if name.endswith(".attn.bias") or name.endswith("attn.masked_bias"):
            mask_total += n
            tag = "  (mask buffer, not a weight)"
        else:
            total += n
        print(f"{name:45s} {str(shape):18s} {dtype:5s} {n:>12,}{tag}")
print()
print("weights:", f"{total:,}")
print("mask buffers:", f"{mask_total:,}")