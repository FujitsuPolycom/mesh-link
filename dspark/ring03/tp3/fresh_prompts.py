"""Held-out tasks for the unchanged eight-row confidence rule."""

TASKS = [
    (
        "island",
        "Continue this short story in a vivid, understated style.\n\nThe ferry to Kettle Island had been canceled for six winters. On Friday the ticket office received",
    ),
    (
        "warehouse",
        "Write the opening of a mystery set in a warehouse.\n\nJun lifted the lid on box 413. The manifest said it held kitchen tiles, but",
    ),
    (
        "intervals",
        "Write Python code to merge overlapping intervals in O(n log n) time.\n\ndef merge_intervals(intervals):\n",
    ),
    (
        "queue",
        "Implement a bounded circular queue with Python lists. Include enqueue and dequeue.\n\nclass CircularQueue:\n    def __init__(self, capacity):\n",
    ),
    (
        "sensors",
        "Summarize the readings and mention any anomalous value.\n"
        + "".join(
            f"Sensor {i} measured {78 if i == 6 else 22 + i % 3} degrees at noon. "
            for i in range(9)
        )
        + "\nSummary:",
    ),
    (
        "notes",
        "Turn these meeting notes into a concise action list. The roof survey is due Tuesday. Omar will send an estimate on Thursday. Inez needs the city permit before booking the crane. The crew will be unavailable the following Friday.\nActions:\n",
    ),
    (
        "pairs",
        "Continue this CSV, one record per line.\nindex,square\n1,1\n2,4\n3,9\n4,16\n5,25\n6,36\n",
    ),
    (
        "letters",
        "Continue the exact format through the alphabet.\nA -> a\nB -> b\nC -> c\nD -> d\nE -> e\n",
    ),
]
