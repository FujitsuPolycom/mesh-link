"""Unseen raw prompts and paired request order for the long DSpark trial."""

TASKS = [
    (
        "observatory",
        "Continue a slow, atmospheric mystery in the first person. Let each scene reveal one physical clue. "
        "Use concrete detail, dialogue and action, and avoid resolving the mystery for at least a thousand words.\n\n"
        "At three in the morning I found the observatory door open and a trail of wet footprints leading "
        "from the telescope to my desk. Snow had been falling for nine hours. The footprints were bare, "
        "and in the middle of each heel was a perfect little circle. I called downstairs to the night porter.\n\n",
    ),
    (
        "lru",
        "Create a Python implementation of a bounded cache with monotonic timeouts, LRU eviction, "
        "get, put, delete, and len, followed by complete unittest cases with a fake clock. "
        "Explain invariants using docstrings. Handle overwrites, expired keys and adversarial ordering.\n\n"
        "from collections import OrderedDict\nfrom time import monotonic\nimport unittest\n\n"
        "class TimedLRU:\n    def __init__(self, capacity, clock=monotonic):\n",
    ),
    (
        "dispatch",
        "Write a detailed incident report for the following ferry dispatch log. Reconstruct the sequence, "
        "quantify the delays, distinguish observations from hypotheses, and give a prioritized follow-up "
        "plan. Include a separate paragraph for each trip.\n\n"
        + "".join(
            f"Trip {i + 1}, dock {1 + i % 3}, departure {7 + i:02}:00, delay {delay} minutes, "
            f"passengers {44 + i * 3}, status {'pump inspection' if delay > 10 else 'routine'}.\n"
            for i, delay in enumerate([0, 1, 2, 1, 0, 19, 23, 35, 16, 8, 4, 2, 0, 0])
        )
        + "\nIncident report\n\nExecutive summary\n",
    ),
    (
        "guide",
        "Write an accessible handbook chapter about reading topographic maps on foot. "
        "Build a running example involving a valley, two possible passes, a river and a ridge. "
        "Include worked distance and elevation calculations and four exercises with solutions. "
        "Aim for a complete chapter of at least 1500 words.\n\n"
        "Chapter 4. Reading the shape of the land\n\n",
    ),
]

STRESS = (
    "maintenance",
    "Prepare a long field engineering report for the following maintenance logs. Compare each turbine "
    "with its neighbors, give specific numerical evidence, and finish with a proposed inspection "
    "plan. Include one substantial numbered section per turbine.\n\n"
    + "".join(
        f"Turbine {i + 1}: {12 + i % 4} hours, bearing {45 + i % 3 + (23 if i == 15 else 0)} C, "
        f"output {780 + i % 7 * 9} kWh, vibration {8 if i == 15 else 2} mm/s, oil stable.\n"
        for i in range(24)
    )
    + "\nField engineering report\n\n",
)


def schedule(*, canonical=False):
    yield (
        "warm",
        "Powers of two are 1, 2, 4,",
        32,
        -1,
        341,
        ("trim", "scored", "later", "target"),
    )
    arms = ("trim", "scored", "later")
    for rep in (0, 1):
        for i, (topic, text) in enumerate(TASKS):
            if canonical and topic != "dispatch":
                continue
            shift = i % 3
            order = arms[shift:] + arms[:shift]
            if rep:
                order = order[::-1]
            if (not rep and i in (0, 2)) or canonical:
                order += ("target",)
            yield topic, text, 384, rep, 4700 + rep * 100 + i, order
        if not rep and not canonical:
            for i in (0, 1):
                topic, text = TASKS[i]
                yield (
                    topic,
                    text,
                    384,
                    rep,
                    0,
                    ("later", "trim", "target") if not i else ("trim", "later"),
                )
    yield (
        *STRESS,
        1024,
        0,
        7138,
        (("trim", "later", "target") if canonical else ("trim", "later")),
    )
