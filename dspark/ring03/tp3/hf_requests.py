"""Bounds for raw requests in the local 16-page DeepSeek qualification runner."""

MAX_TOTAL = 16 * 128 - 17
SHORT_TOTAL = 496
PROMPT_ROWS = (128, 512, 1024)
DRAFT_POLICIES = ("standard", "ahead", "balanced")
COMPARISONS = {"recipe256": 256, "recipe512": 512, "recipe1024": 1024}
ENCODER_TRIALS = {"recipeenc512": 512, "recipeenc1024": 1024}
API_CONTEXT = 1048576
API_PREFILL = 1024


def capacity(mode):
    if mode == "recipeapi":
        return API_PREFILL
    if mode == "recipeprompt":
        import json
        from pathlib import Path

        prompts = json.loads(Path("prompt.json").read_text())
        widths = {r.get("prefill_rows", 128) for r in prompts}
        if len(widths) != 1 or not widths.issubset(PROMPT_ROWS):
            raise ValueError("expected one supported prefill size for this load")
        return widths.pop()
    return COMPARISONS.get(mode, ENCODER_TRIALS.get(mode, 128))


def validate(request):
    size = request.get("prefill_rows", 128)
    if type(size) is not int or size not in PROMPT_ROWS:
        raise ValueError(f"supported prompt capacities are {PROMPT_ROWS}")
    if request.get("draft_policy", "standard") not in DRAFT_POLICIES:
        raise ValueError("unknown draft policy")
    if request.get("encoder_prefill", False) and size <= 256:
        raise ValueError("encoder prefill needs 512 or 1024 rows")
    ids = request["ids"]
    if not ids or any(type(t) is not int or not 0 <= t < 129280 for t in ids):
        raise ValueError("expected a nonempty plain text prompt")
    if (
        type(request["tokens"]) is not int
        or request["tokens"] < 2
        or len(ids) + request["tokens"] > MAX_TOTAL
    ):
        raise ValueError(
            f"got {len(ids)} input tokens. Use at least 2 output tokens and at most {MAX_TOTAL} total"
        )
    if type(request["seed"]) is not int or not 1 <= request["seed"] < 65536:
        raise ValueError("seed must be in 1..65535")


def needs_history(requests):
    if not requests:
        raise ValueError("expected at least one prompt")
    for request in requests:
        validate(request)
    if len({r.get("prefill_rows", 128) for r in requests}) != 1:
        raise ValueError("one prefill size per launch is required")
    return any(len(r["ids"]) + r["tokens"] > SHORT_TOTAL for r in requests)
