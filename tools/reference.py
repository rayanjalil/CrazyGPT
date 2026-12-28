import struct
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
SRC = "data/hf_gpt2"
OUT = "data/reference.bin"
PROMPT = "The capital of France is"
STEPS = 20
tok = AutoTokenizer.from_pretrained(SRC)
model = AutoModelForCausalLM.from_pretrained(SRC, dtype=torch.float32)
model.eval()
ids = tok.encode(PROMPT)
with torch.no_grad():
    logits = model(torch.tensor([ids])).logits[0]
    seq = list(ids)
    for _ in range(STEPS):
        out = model(torch.tensor([seq])).logits[0, -1]
        seq.append(int(out.argmax()))
answer = seq[len(ids):]
with open(OUT, "wb") as f:
    f.write(b"MREF")
    f.write(struct.pack("<3I", len(ids), logits.shape[1], len(answer)))
    f.write(struct.pack("<%di" % len(ids), *ids))
    f.write(struct.pack("<%di" % len(answer), *answer))
    f.write(logits.contiguous().numpy().astype("<f4").tobytes())
print("prompt:", PROMPT)
print("token ids:", ids)
print("top 5 next words:")
probs = torch.softmax(logits[-1], dim=0)
top = torch.topk(probs, 5)
for p, i in zip(top.values.tolist(), top.indices.tolist()):
    print("  %-12r id=%-6d prob=%.4f" % (tok.decode([i]), i, p))
print("continuation:", repr(tok.decode(answer)))
print("saved", tuple(logits.shape), "scores to", OUT)