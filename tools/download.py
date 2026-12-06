from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="openai-community/gpt2",
    local_dir="data/hf_gpt2",
    allow_patterns=["model.safetensors", "vocab.json", "merges.txt", "config.json"],
)
print("done")