"""Download Qwen 2.5 models + reranker to the HF cache."""
from huggingface_hub import snapshot_download

p1 = snapshot_download("Qwen/Qwen2.5-0.5B-Instruct")
print("0.5B_DONE", p1, flush=True)
p2 = snapshot_download("Qwen/Qwen2.5-1.5B-Instruct")
print("1.5B_DONE", p2, flush=True)
p3 = snapshot_download("BAAI/bge-reranker-base")
print("RERANKER_DONE", p3, flush=True)
print("ALL_MODELS_DONE", flush=True)
