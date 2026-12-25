#!/usr/bin/env python3
"""Deterministic task->model router prototype for Noema v1.4.

Given a task, a RAM budget, and the installed set, picks the best
catalogue model that (a) serves the task, (b) is installed (or core),
(c) fits the RAM budget, (d) is Apache-2.0/MIT/core unless custom
licences are explicitly allowed, and (e) has a ready runtime (unless
assume_runtime_ready, for planning future phases). Ordering is fully
deterministic: quality_rank desc, ram_mib asc, name asc. Every
candidate gets a reason; the choice carries a human-readable reason
string for the broker audit log. Falls back to the core entry
(noema-mind / keyword retrieval) when nothing else fits, and reports
unavailable for tasks with no core fallback (transcribe/speak/describe
until their cells exist).

This is the host prototype of the in-OS broker routing table; the
kernel broker remains the deterministic authority (LLM advisory only).
Note: --ram here is the model RAM *budget*; in-OS `ai route <task>
[total_mib]` subtracts a 96 MiB OS reserve from total RAM first.

Usage:
  router.py --task chat --ram 256 [--installed a,b,c] [--allow-custom]
            [--assume-runtime-ready] [--catalogue PATH]
  router.py --list
Default installed set = catalogue entries with status installed/core.
"""
import argparse, json, os, sys

TASKS = ("chat", "code", "embed", "transcribe", "speak", "describe")
ALLOWED_LICENCES = {"apache-2.0", "mit", "core"}
DEFAULT_CATALOGUE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "models",
    "router_catalogue.json")


def rank_for(model, task):
    """quality_rank may be an int or a per-task dict."""
    r = model["quality_rank"]
    return r.get(task, 0) if isinstance(r, dict) else r


def load_catalogue(path=DEFAULT_CATALOGUE):
    with open(path) as f:
        return json.load(f)["models"]


def route(task, ram_budget_mib, installed=None, catalogue=None,
          allow_custom=False, assume_runtime_ready=False):
    """Return {model, reason, considered:[{name, verdict, why}]}."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r} (want one of {TASKS})")
    models = catalogue if catalogue is not None else load_catalogue()
    if installed is None:
        installed = {m["name"] for m in models
                     if m["status"] in ("installed", "core")}
    else:
        installed = set(installed) | {m["name"] for m in models
                                      if m["status"] == "core"}
    considered, eligible = [], []
    for m in sorted(models, key=lambda m: m["name"]):
        name = m["name"]
        if task not in m["tasks"]:
            continue
        if name not in installed:
            verdict, why = "reject", f"not installed (status={m['status']})"
        elif not allow_custom and \
                m["licence"].lower() not in ALLOWED_LICENCES:
            verdict, why = "reject", \
                f"licence {m['licence']} not in Apache-2.0/MIT default set"
        elif not assume_runtime_ready and not m.get("runtime_ready", False):
            verdict, why = "reject", \
                f"runtime not ready: {m.get('runtime_blocker', 'unknown')}"
        elif m["ram_mib"] > ram_budget_mib:
            verdict, why = "reject", \
                f"needs {m['ram_mib']} MiB RAM > budget {ram_budget_mib}"
        else:
            verdict, why = "eligible", \
                f"rank {rank_for(m, task)}, {m['ram_mib']} MiB RAM, " \
                f"{m['licence']}"
            eligible.append(m)
        considered.append({"name": name, "verdict": verdict, "why": why})
    eligible.sort(key=lambda m: (-rank_for(m, task), m["ram_mib"], m["name"]))
    # core fallback is rank-1 by construction; it only wins when no real
    # model is eligible, which the sort already guarantees.
    if eligible:
        best = eligible[0]
        if best["status"] == "core":
            reason = (f"no installed {task} model fits {ram_budget_mib} MiB "
                      f"under licence/runtime rules; core fallback "
                      f"{best['name']}")
        else:
            reason = (f"best eligible {task} model within "
                      f"{ram_budget_mib} MiB: {best['name']} "
                      f"(rank {rank_for(best, task)}, "
                      f"{best['ram_mib']} MiB RAM, {best['licence']})")
        return {"model": best["name"], "reason": reason,
                "considered": considered}
    return {"model": None,
            "reason": f"no {task} model available within "
                      f"{ram_budget_mib} MiB and no core fallback for "
                      f"this task yet",
            "considered": considered}


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=TASKS)
    ap.add_argument("--ram", type=int, help="RAM budget MiB")
    ap.add_argument("--installed", help="comma-separated installed names")
    ap.add_argument("--allow-custom", action="store_true")
    ap.add_argument("--assume-runtime-ready", action="store_true")
    ap.add_argument("--catalogue", default=DEFAULT_CATALOGUE)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv[1:])
    models = load_catalogue(a.catalogue)
    if a.list:
        for m in models:
            print(f"{m['name']:42s} {','.join(m['tasks']):14s} "
                  f"{m['status']:9s} ram={m['ram_mib']:4d}MiB "
                  f"disk={m['disk_mib']:4d}MiB rank={m['quality_rank']} "
                  f"{m['licence']}"
                  f"{'' if m.get('runtime_ready') else ' [runtime pending]'}")
        return 0
    if not a.task or a.ram is None:
        ap.error("--task and --ram required (or --list)")
    installed = a.installed.split(",") if a.installed else None
    result = route(a.task, a.ram, installed, models,
                   allow_custom=a.allow_custom,
                   assume_runtime_ready=a.assume_runtime_ready)
    print(json.dumps(result, indent=1))
    return 0 if result["model"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
