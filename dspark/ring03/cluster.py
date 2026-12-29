"""Control only the four ephemeral lab replicas."""

from concurrent.futures import ThreadPoolExecutor
import subprocess as sp
import sys
import json
from pathlib import Path

root = Path(__file__).resolve().parent
paths = root.parent / "cache" / "ring03-paths.json"


def ssh(i, cmd, body=None):
    options = (
        ["-o", "HostKeyAlias=192.0.2.14", "-o", "HostName=192.0.2.15"]
        if i == 0
        else []
    )
    return sp.check_output(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ConnectTimeout=6",
            *options,
            f"spark-{i}",
            cmd,
        ],
        input=body,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=90,
    ).strip()


def parallel(fn):
    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(fn, range(4)))


def init(i):
    d = ssh(i, "mktemp -d /var/tmp/dspark03-XXXXXXXXXX")
    assert d.startswith("/var/tmp/dspark03-") and d[18:].isalnum()
    return d


def action(i):
    d = dirs[i]
    name = f"mesh-dspark-test-r{i}"
    base = f"cd {d} && "
    own = f'test "$(sudo -n docker inspect -f \'{{{{.Id}}}}\' {name})" = "$(cat container.id)" && '
    if op == "create":
        ssh(i, base + "mkdir -p plugin && rm -f plugin/remote")
        p = "plugin/mesh_draft-0.1.dist-info"
        ssh(
            i,
            base
            + f"mkdir -p {p} && printf '[vllm.general_plugins]\\nmesh_draft = lab_draft:register\\n' > {p}/entry_points.txt && printf 'Name: mesh-draft\\nVersion: 0.1\\n' > {p}/METADATA && cat > plugin/lab_draft.py",
            (root / "lab_draft.py").read_text(),
        )
        width = 7 if "--seven" in sys.argv else 5
        return ssh(
            i, base + f"sudo -n python3 - {i} {width}", (root / "node.py").read_text()
        )
    if op in ("local", "remote", "direct", "fast", "ahead", "adaptive"):
        return ssh(
            i,
            base
            + own
            + (
                f"echo {op} > plugin/remote" if op != "local" else "rm -f plugin/remote"
            ),
        )
    commands = {
        "start": f"sudo -n docker start {name}",
        "stop": f"sudo -n docker stop -t 30 {name}",
        "remove": f"sudo -n docker rm {name}",
        "status": f"sudo -n docker inspect --format '{{{{.State.Status}}}}' {name}; sudo -n docker logs --tail 3 {name} 2>&1 | cut -c1-175",
    }
    return ssh(i, base + own + commands[op])


if __name__ == "__main__":
    op = sys.argv[1]
    if not paths.exists():
        assert op == "create"
        paths.write_text(json.dumps(parallel(init)))
    dirs = json.loads(paths.read_text())
    for i, result in enumerate(parallel(action)):
        print(i, result)
