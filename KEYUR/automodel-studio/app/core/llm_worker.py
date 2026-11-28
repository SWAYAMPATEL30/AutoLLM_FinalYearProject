"""Standalone LLM worker — runs in an ISOLATED SUBPROCESS.

Reads a JSON request from stdin:
    {"prompt": str, "files": [str], "model": str}
Loads Qwen 2.5, parses intent, prints a single JSON line to stdout and exits.
Because it is a separate process, the OS reclaims 100% of its RAM/VRAM
immediately after intent parsing (preventing OOM during training).

Usage:  python app/core/llm_worker.py   (stdin: JSON request)
"""
from __future__ import annotations

import json
import os
import sys

SYSTEM_PROMPT = """You are the context-understanding engine of AutoModel Studio.
Read the user's request and respond with ONLY a valid JSON object (no markdown, no commentary) with exactly these keys:
{
  "domain": "medical|finance|legal|retail|education|code|general",
  "task_type": "classification|regression|instruction_qa|chat|summarization|code|rag",
  "paradigm_hint": "auto|classical_ml|from_scratch|qwen_lora|rag|cloud_handoff",
  "target_size_mb": integer or null,
  "language": "en",
  "epochs": integer or null,
  "search_queries": ["2-3 concise Hugging Face dataset search queries"],
  "model_family": "llama-3|mistral|qwen2.5|generic|null",
  "model_size_b": number or null,
  "zero_training": true|false
}
Rules:
- paradigm_hint is "cloud_handoff" only when the user explicitly asks for a 7B+ LLM or cloud GPU.
- paradigm_hint is "from_scratch" only when the user explicitly asks for from-scratch / no pretrained weights.
- paradigm_hint is "rag" only when documents/PDFs are the primary input for a QA assistant.
- paradigm_hint is "classical_ml" only for tabular CSV prediction tasks.
- Otherwise use "auto"."""


def main() -> int:
    try:
        request = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        print(json.dumps({"error": "bad_request"}))
        return 1

    prompt = request.get("prompt", "")
    files = request.get("files", [])
    model = request.get("model") or os.environ.get("AUTOMODEL_CONTEXT_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model_obj = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )
        model_obj.eval()

        user_msg = f"User request: {prompt}\nUploaded files: {', '.join(files) if files else 'none'}"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            out = model_obj.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

        # Explicitly free GPU/CPU memory before exit (belt & suspenders).
        del model_obj, tokenizer, inputs, out
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        print(json.dumps({"ok": True, "response": response, "model": model}))
        return 0
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
