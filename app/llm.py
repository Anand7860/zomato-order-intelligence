
from functools import lru_cache
from threading import Lock
from typing import Any, cast

import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

DEVICE = "cpu"
SEED = 42

_GENERATION_LOCK = Lock()


@lru_cache(maxsize=1)
def load_llm():

    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    print(f"Loading local LLM: {MODEL_NAME}")

    tokenizer = cast(
        Any,
        AutoTokenizer.from_pretrained(
            MODEL_NAME
        )
    )

    model = cast(
        Any,
        AutoModelForCausalLM.from_pretrained(
            MODEL_NAME
        )
    )

    model.to(torch.device(DEVICE))

    model.eval()

    print("Local LLM loaded successfully.")

    return tokenizer, model


def generate_text(
    prompt: str,
    max_new_tokens: int = 64,
    system_prompt: str = (
        "Follow the instructions carefully. "
        "Return only the requested output."
    )
) -> str:

    with _GENERATION_LOCK:

        tokenizer, model = load_llm()

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        assert isinstance(formatted_prompt, str)

        inputs = tokenizer(
            formatted_prompt,
            return_tensors="pt"
        ).to(DEVICE)

        with torch.inference_mode():

            output = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        input_length = inputs[
            "input_ids"
        ].shape[1]

        generated_tokens = output[
            0, input_length:
        ]

        response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        ).strip()

        return response
