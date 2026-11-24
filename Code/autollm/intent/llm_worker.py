import os
import sys
import json
import re
import argparse

def main():
    parser = argparse.ArgumentParser(description="Isolated LLM Intent Extraction Worker")
    parser.add_argument("--prompt", type=str, required=True, help="User prompt to extract intent from")
    args = parser.parse_args()

    prompt = args.prompt.strip()
    if not prompt:
        print(json.dumps({"error": "Empty prompt"}))
        sys.exit(1)

    candidates = [
        r"D:\Final-year-project\hf_cache\hub\models--Qwen--Qwen2.5-Coder-1.5B-Instruct\snapshots",
        r"D:\Final-year-project\hf_cache\models--Qwen--Qwen2.5-Coder-1.5B-Instruct\snapshots",
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots")
    ]
    model_path = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
    for c in candidates:
        if os.path.exists(c):
            snaps = [d for d in os.listdir(c) if os.path.isdir(os.path.join(c, d))]
            if snaps:
                model_path = os.path.join(c, snaps[0])
                break

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM

        can_use_cuda = torch.cuda.is_available() and (torch.cuda.mem_get_info()[0] > 2.0 * (1024**3))
        device = "cuda" if can_use_cuda else "cpu"
        dtype = torch.bfloat16 if can_use_cuda and torch.cuda.is_bf16_supported() else (torch.float16 if can_use_cuda else torch.float32)

        tok = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            device_map=device,
            low_cpu_mem_usage=True
        )
        model.eval()

        sys_msg = (
            "You are an autonomous AI dataset architect.\n"
            "Given a user prompt, extract the core semantic intent and formulate 2-3 concise Hugging Face search queries.\n"
            "Rules:\n"
            "- 'domain': broad professional domain (e.g. Healthcare, Finance, Agriculture, Robotics, Cybersecurity, Education, Software Engineering, etc.)\n"
            "- 'task_type': chat, classification, summarization, or instruction_qa\n"
            "- 'search_queries': list of 2-3 concise Hugging Face dataset search queries (1-3 words each, e.g. ['diabetes', 'diabetes qa'])\n"
            "Respond ONLY with a valid JSON object:\n"
            '{"domain": "...", "task_type": "...", "search_queries": ["...", "..."]}'
        )

        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt}
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok([text], return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(**inputs, max_new_tokens=90, do_sample=False)

        gen = tok.decode(outputs[0][len(inputs.input_ids[0]):], skip_special_tokens=True).strip()

        # Extract JSON
        json_match = re.search(r"\{[\s\S]*\}", gen)
        if json_match:
            parsed = json.loads(json_match.group(0))
            print(json.dumps(parsed))
            sys.exit(0)
        else:
            print(json.dumps({"domain": "General", "task_type": "chat", "search_queries": [prompt[:40]]}))
            sys.exit(0)
    except Exception as e:
        print(json.dumps({"error": str(e), "domain": "General", "task_type": "chat", "search_queries": [prompt[:40]]}))
        sys.exit(1)

if __name__ == "__main__":
    main()
