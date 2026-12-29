"""Independent greedy reference using the checkpoint's Transformers implementation."""

import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from prepare import CACHE, MODELS, folder


def main():
    torch.set_num_threads(8)
    for name in MODELS:
        tok = AutoTokenizer.from_pretrained(folder(name), local_files_only=True)
        ids = tok.apply_chat_template(
            [
                dict(
                    role="user",
                    content="What is the capital of France? Answer in one sentence.",
                )
            ],
            add_generation_prompt=True,
            enable_thinking=False,
            tokenize=True,
            return_dict=False,
        )
        model = AutoModelForCausalLM.from_pretrained(
            folder(name),
            dtype=torch.float32,
            local_files_only=True,
            attn_implementation="eager",
        )
        x = torch.tensor([ids])
        output = model.generate(
            x,
            attention_mask=torch.ones_like(x),
            do_sample=False,
            max_new_tokens=24,
            pad_token_id=tok.eos_token_id,
        )
        generated = output[0, len(ids) :].tolist()
        data = dict(ids=ids, generated=generated, text=tok.decode(generated))
        (CACHE / f"{name}-ref.json").write_text(json.dumps(data))
        print(name, data["text"])
        del model


if __name__ == "__main__":
    main()
