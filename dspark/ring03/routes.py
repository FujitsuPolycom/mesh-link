"""Compare native drafting, the rank 1 LAN and the rank 0 direct cable at TP4."""

import json
import subprocess as sp
import sys
from cluster import root, ssh, paths
from sweep import bench

out = root / "routes"
modes = ("local", "remote", "direct")
orders = ("012", "210", "120", "021", "201", "102")


def run():
    out.mkdir(exist_ok=False)
    for mode in modes:
        bench(mode, "list", 96, f"warm-{mode}", out, 7)
    for i, order in enumerate(orders):
        for j, d in enumerate(order):
            bench(modes[int(d)], "list", 384, f"fixed{i}-{j}", out, 7)
    for i, mode in enumerate(
        ("local", "remote", "direct", "direct", "remote", "local")
    ):
        for topic in (
            ("code", "story", "long") if i % 2 == 0 else ("long", "story", "code")
        ):
            bench(mode, topic, 192, f"mix{i}-{topic}", out, 7)
    for rank, mode in enumerate(("direct", "remote")):
        bench(mode, "smoke", 24, "flush-" + mode, out, 7)
        d = json.loads(paths.read_text())[rank]
        trace = ssh(rank, f"sudo -n cat {d}/stats/mesh.csv").splitlines()
        first = max(i for i, s in enumerate(trace) if s.startswith("1,"))
        (out / f"{mode}.csv").write_text("\n".join(trace[first:]) + "\n")
    sp.run([sys.executable, "-B", root / "cluster.py", "local"], check=True)


if __name__ == "__main__":
    run()
