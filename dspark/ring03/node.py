"""Create only the private lab container using this node's stopped 1214 configuration."""

import http.client
import json
import socket
import subprocess
import sys
from pathlib import Path

rank = int(sys.argv[1])
width = int(sys.argv[2])
assert width in (5, 7)
base = f"sr-lab-deepseek-v41-flash-r{rank}"
name = f"mesh-dspark-test-r{rank}"
lab = Path.cwd().resolve()
assert lab.parent == Path("/var/tmp") and lab.name.startswith("dspark03-")


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


old = json.loads(docker("inspect", base))[0]
assert (
    old["State"]["Status"] == "exited"
    and old["Image"]
    == "sha256:68bb90e5f871f26b40fc8fa467b03c3bc6b5406e2dd6f821dd5b552d2bc5789b"
)
cfg = old["Config"]
host = old["HostConfig"]
assert not host["Privileged"] and not host["Binds"]
for m in host["Mounts"]:
    if m["Target"] in ("/run/sparkring/sircl/receipts", "/run/sparkring/stats"):
        dst = lab / m["Target"].split("/")[-1]
        dst.mkdir(exist_ok=True)
        m["Source"] = str(dst)
    src = Path(m["Source"]).resolve(strict=True)
    if m["Target"] in ("/cache", "/models/target"):
        assert (
            subprocess.check_output(
                ["findmnt", "-no", "SOURCE,FSTYPE", "-T", str(src)], text=True
            ).strip()
            == "/dev/nvme0n1p2 ext4"
        )
        if m["Target"] == "/models/target":
            assert (
                m["ReadOnly"] and src.name == "8108c1f477ea07125394e8be834696f6f9b13cfe"
            )
host["Mounts"].append(
    dict(Type="bind", Source=str(lab / "plugin"), Target="/lab", ReadOnly=True)
)
env = dict(s.split("=", 1) for s in cfg["Env"])
env["PYTHONPATH"] = "/lab:" + env["PYTHONPATH"]
env["VLLM_PLUGINS"] += ",mesh_draft"
env["MESH_RANK"] = str(rank)
cfg["Env"] = [f"{k}={v}" for k, v in env.items()]
cmd = cfg["Cmd"]


def change(flag, value):
    cmd[cmd.index(flag) + 1] = value


assert cmd[cmd.index("--node-rank") + 1] == str(rank)
change("--port", "18015")
change("--master-port", "29857")
if "--host" in cmd:
    change("--host", "127.0.0.1")
change(
    "--speculative-config",
    json.dumps(
        dict(
            method="dspark",
            num_speculative_tokens=width,
            draft_sample_method="greedy",
            rejection_sample_method="standard",
            enable_adaptive_verification=False,
        )
    ),
)
if width == 7:
    capture = json.loads(cmd[cmd.index("--compilation-config") + 1])
    # This lab only admits one active sequence. Avoid tuning unused batch sizes.
    sizes = [width, width + 1]
    capture["cudagraph_capture_sizes"] = sizes
    change("--compilation-config", json.dumps(capture))
    change("--max-cudagraph-capture-size", str(max(sizes)))
cmd[cmd.index("--enable-prefix-caching")] = "--no-enable-prefix-caching"
cfg.update(
    Labels={"lab.dspark": lab.name}, Image=old["Image"], HostConfig=host, Hostname=""
)


class Docker(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX)
        self.sock.connect("/var/run/docker.sock")


client = Docker("localhost", timeout=45)
client.request(
    "POST",
    "/containers/create?name=" + name,
    body=json.dumps(cfg),
    headers={"Content-Type": "application/json"},
)
r = client.getresponse()
result = json.loads(r.read())
if r.status != 201:
    raise RuntimeError(result["message"][:350])
print(name, result["Id"], flush=True)
(lab / "container.id").write_text(result["Id"])
