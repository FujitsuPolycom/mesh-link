"""Mirror remote soak progress and collect durable receipts after shutdown."""

from concurrent.futures import ThreadPoolExecutor
import json
import subprocess as sp
import time
import sys
from night_lab import hosts, manifest, state, remote, end

doc = json.loads(manifest.read_text())


def fetch(h):
    work = doc["hosts"][h][1]
    raw = remote(
        h,
        f"""cd {work}
if test -e exit.code; then cat exit.code; else echo running; fi
if test -e summary.json; then cat summary.json
else tail -2 run.log; fi""",
    )
    code, _, rest = raw.partition("\n")
    result = {"exit": code}
    if rest.startswith("{"):
        result.update(json.loads(rest))
    else:
        result["last"] = rest
    return result


def replace(path, text):
    tmp = path.with_suffix(".partial")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def update():
    with ThreadPoolExecutor(4) as pool:
        snapshots = dict(zip(hosts, pool.map(fetch, hosts), strict=True))
    finished = all(r["exit"] != "running" for r in snapshots.values())
    ranks = [snapshots[h] for h in hosts[1:]]
    lead = ranks[0]
    ok = (
        finished
        and all(r["exit"] == "0" for r in snapshots.values())
        and all(r.get("phase") == "finished" for r in ranks)
    )
    if ok:
        ok = (
            len({r["last_digest"] for r in ranks}) == 1
            and len({r["cycles"] for r in ranks}) == 1
        )
    status = (
        "Completed"
        if ok
        else (
            "Stopped early or incomplete"
            if finished
            or any(
                s.get("phase") == "failed" or s["exit"] not in ("running", "0")
                for s in snapshots.values()
            )
            else "Running"
        )
    )
    lines = [
        "# Overnight TP3 and RTX 5090 check",
        "",
        f"**{status}** · Updated {time.strftime('%Y-%m-%d %H:%M:%S %Z')} on workstation.",
        "",
        "Three Sparks verify greedy DeepSeek 1214 proposals. One RTX 5090 takes turns between independent histories. No Jetson hardware participates. The hard cutoff is 05:45 Central on December 19.",
        "",
    ]
    if lead.get("totals"):
        t = lead["totals"]
        lines += [
            f"Rank 0 has recorded **{t['requests']:,} requests** and **{t['tokens']:,} generated tokens** in {t['cycles']:,} complete cycles.",
            "",
            f"- Two-stream cycles {t.get('cycles_2', 0):,}",
            f"- Four-stream cycles {t.get('cycles_4', 0):,}",
            f"- Proposed IDs checked by replaying the same histories in isolation {t['matched_draft_ids']:,}",
            f"- Target-only comparisons {t['controls']:,}, with {t['differences']:,} differing continuations",
            f"- Accepted draft tokens {t['accepted']:,} of {7 * t['rounds']:,} offered",
            "",
        ]
    lines += [
        "| Host | Status | Complete cycles | Last GPU temperature | Process swap |",
        "|---|---|---:|---:|---:|",
    ]
    for h, r in snapshots.items():
        res = r.get("last_resources", {})
        phase = r.get("phase", r["exit"])
        if r["exit"] != "running":
            phase = f"exit {r['exit']}"
        lines.append(
            f"| {h} | {phase} | {r.get('cycles', '—')} | {res.get('temperature', '—')} | {res.get('VmSwap', '—')} |"
        )
    lines += [
        "",
        "Temperatures are in °C and swap is in KiB. Totals cover completed cycles only. A differing target-only output is retained for review. A draft replay mismatch aborts the run.",
        "",
    ]
    for h, r in snapshots.items():
        if r.get("error"):
            lines.append(f"- {h} reported {r['error']}")
    replace(state / "snapshot.json", json.dumps(snapshots, indent=2))
    replace(state / "README.md", "\n".join(lines))
    if finished:
        for h, r in snapshots.items():
            work = doc["hosts"][h][1]
            files = ["exit.code", "source.sha256", "run.log"] + (
                ["draft.jsonl"] if h == "rtx5090-host" else ["cycles.jsonl", "summary.json"]
            )
            dest = state / h
            dest.mkdir(exist_ok=True)
            for f in files:
                if (dest / f).exists():
                    continue
                part = dest / (f + ".part")
                cmd = [
                    "scp",
                    "-q",
                    "-oBatchMode=yes",
                    "-oConnectTimeout=7",
                    "-oStrictHostKeyChecking=yes",
                    f"{h}:{work}/{f}",
                    part,
                ]
                if sp.run(cmd, timeout=120).returncode == 0:
                    part.replace(dest / f)
                elif ok:
                    raise RuntimeError(f"missing {h} {f}")
    return finished


if __name__ == "__main__":
    if "--follow" not in sys.argv:
        update()
    else:
        while True:
            try:
                if update():
                    break
            except Exception as e:
                print(time.ctime(), repr(e), flush=True)
            if time.time() > end + 3600:
                break
            time.sleep(180)
