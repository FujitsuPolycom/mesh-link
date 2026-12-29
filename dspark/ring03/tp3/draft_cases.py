"""Fresh seeded requests for the RTX draft latency and allocation comparison."""


def prompts():
    return [
        ("warm", "The first few squares are 1, 4, 9, 16,", 32),
        (
            "prose",
            "Continue this scene in a quiet, grounded voice, with specific physical details and dialogue.\n\nThe last time Anne had seen the greenhouse it had no windows. Now, in the dark, someone was polishing the glass from the inside. She",
            192,
        ),
        (
            "code",
            "Implement a stable merge of several sorted integer streams in Python. Use heapq and include complete tests for duplicates, empty input and descending order.\n\nimport heapq\nfrom collections.abc import Iterator, Iterable\n\ndef merge_streams(streams: Iterable[Iterable[int]]) -> Iterator[int]:\n",
            192,
        ),
        (
            "report",
            "Analyze the monthly system uptime records. Write a detailed exception report with timestamps, comparison and proposed next steps for each zone.\n"
            + "".join(
                f"Zone {i}: scheduled 720 h, recorded {617 if i == 7 else 715 + i % 5} h, incidents {12 if i == 7 else i % 3}.\n"
                for i in range(1, 15)
            )
            + "\nUptime report\n\nSummary\n",
            256,
        ),
    ]


def draft_order(i):
    yield 128, "target", 0, False, "control"
    variants = ["standard", "ahead", "balanced"]
    j = (i - 1) % 3
    order = variants[j:] + variants[:j]
    for rep in range(2 if i else 1):
        for variant in order if rep == 0 else order[::-1]:
            yield 128, "trim", rep, False, variant
