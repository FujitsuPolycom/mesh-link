"""Fetch pinned weights and tokenizer assets only, with a resumable, SHA-checked shard reader."""

from pathlib import Path
import json, sys, requests
import fetch_mistral as fetch

BASE = "https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/resolve/79ff2f57e1debb9133b79db88fccacb63019268c/"
ROOT = Path(__file__).resolve().parent
fetch.BASE = BASE
fetch.FILES = json.loads((ROOT / "files.json").read_text())
if __name__ == "__main__":
    dest = ROOT / "model"
    dest.mkdir(exist_ok=True)
    for name in [
        "config.json",
        "generation_config.json",
        "model.safetensors.index.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer-compat/tokenizer_config.json",
        "tokenizer-compat/chat_template.jinja",
        "tiktoken.model",
        "LICENSE",
        "README.md",
        "README-tokenizer.md",
    ]:
        path = dest / name
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            r = requests.get(BASE + name, timeout=90)
            r.raise_for_status()
            path.write_bytes(r.content)
    for i in sys.argv[1:]:
        fetch.download(dest, sorted(fetch.FILES)[int(i) - 1])
