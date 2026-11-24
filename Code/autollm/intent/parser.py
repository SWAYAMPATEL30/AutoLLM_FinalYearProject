import re
import os
import sys
import json
import gc
from typing import Optional, Dict, Any, List
from autollm.intent.schemas import (
    PipelineSpec,
    RouteType,
    TaskType,
    DeviceType,
)
from autollm.estimator.hardware_calc import HardwareEstimator

class IntentParser:
    """
    Extracts structured ML specifications from free-text user prompts.
    Uses local Qwen 2.5 Coder 1.5B for zero-shot semantic intent parsing,
    with an automated lightweight linguistic fallback for resilience.
    """

    def __init__(self, force_cpu: bool = False, use_llm: bool = True):
        self.estimator = HardwareEstimator(force_cpu=force_cpu)
        self.use_llm = use_llm

    @staticmethod
    def get_qwen_path() -> str:
        candidates = [
            r"D:\Final-year-project\hf_cache\hub\models--Qwen--Qwen2.5-Coder-1.5B-Instruct\snapshots",
            r"D:\Final-year-project\hf_cache\models--Qwen--Qwen2.5-Coder-1.5B-Instruct\snapshots",
            os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-Coder-1.5B-Instruct/snapshots")
        ]
        for c in candidates:
            if os.path.exists(c):
                snaps = [d for d in os.listdir(c) if os.path.isdir(os.path.join(c, d))]
                if snaps:
                    return os.path.join(c, snaps[0])
        return "Qwen/Qwen2.5-Coder-1.5B-Instruct"

    def _parse_with_qwen(self, prompt: str) -> Optional[Dict[str, Any]]:
        """
        Executes isolated subprocess LLM inference to semantically extract domain,
        task type, and exact Hugging Face search queries.
        Running in an isolated worker ensures 100% of memory is reclaimed by Windows OS immediately upon completion,
        completely eliminating server memory leaks and pagefile commit crashes.
        """
        try:
            import subprocess
            worker_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_worker.py")
            cmd = [sys.executable, worker_script, "--prompt", prompt]
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=80)
            if res.returncode == 0 and res.stdout:
                json_match = re.search(r"\{[\s\S]*\}", res.stdout)
                if json_match:
                    parsed = json.loads(json_match.group(0))
                    print(f"[LLM Intent Subprocess] Successfully extracted: domain='{parsed.get('domain')}', task='{parsed.get('task_type')}', queries={parsed.get('search_queries')}")
                    return parsed
        except Exception as e:
            print(f"[LLM Intent Subprocess] Notice: Subprocess parser notice ({e}).")
        return None

    def parse(self, prompt: str) -> PipelineSpec:
        text = prompt.lower().strip()

        # 1. Zero-Shot Intent Extraction via Local Qwen Model (Isolated Subprocess)
        parsed_llm = self._parse_with_qwen(prompt) if self.use_llm else None

        search_queries: List[str] = []
        if parsed_llm:
            domain = str(parsed_llm.get("domain", "General")).strip()
            raw_task = str(parsed_llm.get("task_type", "chat")).lower().strip()
            if "classif" in raw_task:
                task_type = TaskType.CLASSIFICATION
            elif "summar" in raw_task:
                task_type = TaskType.SUMMARIZATION
            elif "chat" in raw_task or "convers" in raw_task:
                task_type = TaskType.CHAT
            else:
                task_type = TaskType.INSTRUCTION_QA
            search_queries = parsed_llm.get("search_queries", [])
            dataset_query = search_queries[0] if search_queries else domain
            core_keywords = search_queries if search_queries else [domain]
        else:
            # Universal linguistic fallback: extracts core noun-like keywords without hardcoded domain lists
            stop_words = {
                "create", "a", "an", "the", "chatbot", "bot", "assistant", "which", "will", "answer",
                "answers", "answering", "question", "questions", "all", "part", "one", "of", "its",
                "usecase", "is", "in", "app", "to", "for", "and", "or", "on", "with", "helps", "help",
                "helping", "tool", "that", "build", "make", "give", "me", "can", "determine", "suggest",
                "suggests", "suggesting", "every", "query", "queries", "regarding", "under", "gb", "mb",
                "personal", "related", "because", "tell", "tells", "about", "what", "how", "why",
                "when", "where", "who", "i", "my", "mine", "am", "you", "your", "yours", "our", "ours",
                "everyday", "daily", "weekly", "monthly", "routine", "regular", "common", "simple",
                "basic", "easy", "best", "good", "maintain", "maintaining", "level", "levels", "body"
            }
            words = [w for w in re.findall(r"[a-zA-Z0-9_-]+", text) if w not in stop_words and len(w) > 2]
            domain = words[0].title() if words else "General"
            dataset_query = " ".join(words[:3]) if words else prompt
            core_keywords = words[:4]
            search_queries = [dataset_query]
            task_type = TaskType.CHAT if any(w in text for w in ["chat", "chatbot", "assistant"]) else TaskType.INSTRUCTION_QA

        # 2. Route Selection
        route = RouteType.PEFT_FINETUNE
        if any(w in text for w in ["scratch", "from scratch"]):
            route = RouteType.FROM_SCRATCH
        elif any(w in text for w in ["rag", "retrieval", "vector", "pdf"]):
            route = RouteType.RAG

        # 3. Target Size Extraction (e.g. "under 2GB", "500MB", "1.5 GB")
        target_size_mb = 1024.0  # default 1GB
        size_gb_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:gb|gigabytes?)', text)
        size_mb_match = re.search(r'(\d+(?:\.\d+)?)\s*(?:mb|megabytes?)', text)

        if size_gb_match:
            target_size_mb = float(size_gb_match.group(1)) * 1024.0
        elif size_mb_match:
            target_size_mb = float(size_mb_match.group(1))

        # 4. Language Detection
        language = "English"
        if "hindi" in text:
            language = "Hindi"
        elif "spanish" in text:
            language = "Spanish"
        elif "multilingual" in text:
            language = "Multilingual"

        # 5. Hardware Feasibility
        hw_estimate = self.estimator.inspect_system()
        target_device = hw_estimate.device

        # Hyperparameter tuning based on intent, natural language prompts, and hardware
        epochs = 3
        batch_size = 8 if target_device == DeviceType.CUDA else 4
        lr = 3e-4 if target_device == DeviceType.CUDA else 5e-4

        # Check explicit epoch request in prompt (e.g., "train for 5 epochs", "epochs: 4", "6 epochs")
        epoch_match = re.search(r'\b(?:train\s+for\s+|epochs?[:\s=]+)(\d+)\s*(?:epochs?)?\b', text)
        if not epoch_match:
            epoch_match = re.search(r'\b(\d+)\s+epochs?\b', text)

        if epoch_match:
            try:
                parsed_epochs = int(epoch_match.group(1))
                epochs = max(1, min(15, parsed_epochs))
            except Exception:
                epochs = 3
        elif "fast" in text or "quick" in text:
            epochs = 2
        elif "deep" in text or "thorough" in text or "high accuracy" in text or "precision" in text or "accurate" in text:
            epochs = 5
        else:
            epochs = 3

        # Domain-aware context length
        max_seq_len = 512 if any(k in domain.lower() for k in ["medical", "legal", "code", "aerospace", "science"]) else 256
        base_model = "autollm-mini-gpt" if route == RouteType.FROM_SCRATCH else "Qwen/Qwen2.5-Coder-1.5B-Instruct"

        return PipelineSpec(
            raw_prompt=prompt,
            domain=domain,
            task_type=task_type,
            route=route,
            target_device=target_device,
            target_size_mb=target_size_mb,
            language=language,
            base_model=base_model,
            dataset_query=dataset_query,
            search_queries=search_queries,
            core_keywords=core_keywords,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=lr,
            max_seq_len=max_seq_len,
            hardware_estimate=hw_estimate
        )
