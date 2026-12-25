#!/usr/bin/env python3
"""Fixed-prompt eval harness for Noema model packs (v1.4 acceptance).

Runs each prompt in eval/prompts.json through runtime/llm_host (greedy,
ChatML) per pack, scores deterministic checks (contains / contains_any
/ not_contains / min_words / json_valid / json_keys /
json_value_contains), records latency + generation tok/s, prints a
comparison table and optionally writes full results JSON (outputs
verbatim). This measures basic instruction behaviour of small models;
it is not a general intelligence benchmark.

Usage:
  eval_models.py pack.noempack [pack2.noempack ...]
                 [--prompts eval/prompts.json] [--out eval/results.json]
                 [--llm-host runtime/llm_host]
"""
import argparse, json, os, re, subprocess, sys, time


def extract_json(text):
    """First balanced {...} object in text (code fences tolerated)."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
    return None


def run_checks(output, checks):
    """Return {check_name: (passed, detail)}."""
    low = output.lower()
    results = {}
    if "contains" in checks:
        missing = [c for c in checks["contains"] if c.lower() not in low]
        results["contains"] = (not missing,
                               f"missing {missing}" if missing else "all present")
    if "contains_any" in checks:
        hit = [c for c in checks["contains_any"] if c.lower() in low]
        results["contains_any"] = (bool(hit), f"hit {hit}" if hit else "none")
    if "not_contains" in checks:
        bad = [c for c in checks["not_contains"] if c.lower() in low]
        results["not_contains"] = (not bad,
                                   f"found {bad}" if bad else "clean")
    if "min_words" in checks:
        n = len(output.split())
        results["min_words"] = (n >= checks["min_words"],
                                f"{n} words (min {checks['min_words']})")
    obj = extract_json(output) if any(
        k.startswith("json") for k in checks) else None
    if checks.get("json_valid"):
        results["json_valid"] = (obj is not None,
                                 "parsed" if obj is not None else "no JSON object")
    if "json_keys" in checks:
        missing = [k for k in checks["json_keys"]
                   if not isinstance(obj, dict) or k not in obj]
        results["json_keys"] = (not missing,
                                f"missing {missing}" if missing else "all keys")
    if "json_value_contains" in checks:
        bad = []
        for k, sub in checks["json_value_contains"].items():
            v = obj.get(k) if isinstance(obj, dict) else None
            if not isinstance(v, str) or sub.lower() not in v.lower():
                bad.append(k)
        results["json_value_contains"] = (
            not bad, f"bad {bad}" if bad else "values match")
    return results


def eval_pack(llm_host, pack, prompts, prompt_suffix="", llm_args=()):
    rows = []
    for p in prompts:
        t0 = time.time()
        r = subprocess.run(
            [llm_host, pack, p["prompt"] + prompt_suffix, str(p["max_tokens"])] + list(llm_args),
            capture_output=True, text=True, timeout=300)
        wall = time.time() - t0
        out = r.stdout.strip()
        checks = run_checks(out, p["checks"])
        passed = all(v[0] for v in checks.values()) and r.returncode == 0
        m = re.search(r"generated: (\d+) tok in [\d.]+s \(([\d.]+) tok/s\)",
                      r.stderr)
        rows.append({
            "id": p["id"], "category": p["category"],
            "prompt": p["prompt"] + prompt_suffix, "output": out,
            "passed": passed,
            "checks": {k: {"passed": v[0], "detail": v[1]}
                       for k, v in checks.items()},
            "wall_s": round(wall, 3),
            "gen_tokens": int(m.group(1)) if m else None,
            "gen_tok_s": float(m.group(2)) if m else None,
            "exit": r.returncode,
        })
        print(f"  {p['id']:20s} {'PASS' if passed else 'FAIL'} "
              f"{wall:6.2f}s  {out[:80]!r}", flush=True)
    return rows


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("packs", nargs="+")
    ap.add_argument("--prompts", default="eval/prompts.json")
    ap.add_argument("--out")
    ap.add_argument("--llm-host", default="runtime/llm_host")
    ap.add_argument("--no-think", action="store_true",
                    help="forward --no-think to llm_host (Qwen3 empty "
                         "think-block prefix; /no_think soft switch "
                         "measured ignored by greedy Qwen3-0.6B)")
    ap.add_argument("--prompt-suffix", default="",
                    help="appended to every prompt, e.g. ' /no_think' "
                         "for Qwen3 thinking-mode models")
    a = ap.parse_args(argv[1:])
    try:
        os.nice(10)
    except OSError:
        pass
    with open(a.prompts) as f:
        prompts = json.load(f)["prompts"]
    all_results = {}
    for pack in a.packs:
        label = os.path.basename(pack)
        print(f"=== {label} ===", flush=True)
        rows = eval_pack(a.llm_host, pack, prompts, a.prompt_suffix,
                         ("--no-think",) if a.no_think else ())
        all_results[label] = rows
    print("\n| Prompt | " + " | ".join(all_results) + " |")
    print("|---|" + "---|" * len(all_results))
    for i, p in enumerate(prompts):
        cells = []
        for label, rows in all_results.items():
            r = rows[i]
            cells.append(f"{'PASS' if r['passed'] else 'FAIL'} "
                         f"({r['wall_s']:.1f}s)")
        print(f"| {p['id']} | " + " | ".join(cells) + " |")
    for label, rows in all_results.items():
        npass = sum(r["passed"] for r in rows)
        checks_pass = sum(c["passed"] for r in rows
                          for c in r["checks"].values())
        checks_total = sum(len(r["checks"]) for r in rows)
        print(f"{label}: {npass}/{len(rows)} prompts, "
              f"{checks_pass}/{checks_total} checks, "
              f"total wall {sum(r['wall_s'] for r in rows):.1f}s")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(all_results, f, indent=1)
            f.write("\n")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
