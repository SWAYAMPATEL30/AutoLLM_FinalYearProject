import json
import os
from typing import List, Dict, Any, Tuple
from autollm.intent.schemas import InstructionSample

class DatasetFormatter:
    """
    Normalizes diverse dataset schemas into uniform instruction-tuning JSONL format.
    Standard format: {"instruction": str, "input": str, "output": str}
    """

    @staticmethod
    def normalize_sample(raw: Dict[str, Any]) -> InstructionSample:
        # Case-insensitive lookup dictionary
        lower_dict = {str(k).lower().strip(): v for k, v in raw.items() if v is not None}

        # Check standard fields across diverse domain schemas (healthcare, finance, coding, QA)
        q_keys = [
            "instruction", "prompt", "question", "patient_question", "patient", "query",
            "input_text", "problem", "q", "user", "human", "text_input"
        ]
        context_keys = ["input", "context", "history", "background", "system"]
        a_keys = [
            "output", "response", "answer", "doctor_response", "doctor", "completion",
            "target_text", "solution", "a", "assistant", "bot", "reply", "target"
        ]

        instruction = next((str(lower_dict[k]).strip() for k in q_keys if k in lower_dict and lower_dict[k] and str(lower_dict[k]).strip()), "")
        input_data = next((str(lower_dict[k]).strip() for k in context_keys if k in lower_dict and lower_dict[k] and str(lower_dict[k]).strip() and lower_dict[k] != instruction), "")
        output = next((str(lower_dict[k]).strip() for k in a_keys if k in lower_dict and lower_dict[k] and str(lower_dict[k]).strip() and lower_dict[k] != instruction), "")

        # Clean xml/markdown wrappers like <answer>...</answer> or <response>...</response>
        if output:
            import re
            output = re.sub(r'</?(?:answer|response|output|assistant)>', '', output).strip()

        # If it's a raw text corpus (like Shakespeare/poetry)
        if not instruction and not output and "text" in lower_dict:
            full_text = str(lower_dict["text"]).strip()
            # Split into prompt & continuation
            parts = full_text.split("\n", 1)
            instruction = f"Continue the following passage: {parts[0][:100]}"
            output = parts[1][:500] if len(parts) > 1 else parts[0]

        return InstructionSample(
            instruction=str(instruction).strip(),
            input=str(input_data).strip(),
            output=str(output).strip()
        )

    @classmethod
    def save_splits(
        cls,
        samples: List[InstructionSample],
        output_dir: str,
        val_ratio: float = 0.1
    ) -> Tuple[str, str, int, int]:
        os.makedirs(output_dir, exist_ok=True)
        split_idx = int(len(samples) * (1.0 - val_ratio))
        train_samples = samples[:split_idx]
        val_samples = samples[split_idx:] if split_idx < len(samples) else samples[:max(1, len(samples)//5)]

        train_path = os.path.join(output_dir, "train.jsonl")
        val_path = os.path.join(output_dir, "val.jsonl")

        with open(train_path, "w", encoding="utf-8") as f:
            for s in train_samples:
                f.write(json.dumps(s.model_dump(), ensure_ascii=False) + "\n")

        with open(val_path, "w", encoding="utf-8") as f:
            for s in val_samples:
                f.write(json.dumps(s.model_dump(), ensure_ascii=False) + "\n")

        return train_path, val_path, len(train_samples), len(val_samples)
