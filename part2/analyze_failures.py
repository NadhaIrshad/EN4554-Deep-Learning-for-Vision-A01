"""Failure analysis (Step 4) from saved predictions. No GPU needed.

    python analyze_failures.py                     # uses outputs/part2_tool_agent
    python analyze_failures.py --out-dir <dir>

Every test request that fails any metric gets one category (agent_core.FAILURE_CATEGORIES, assigned in
agent_core.score_example). Writes to the output dir:
  failure_counts.csv       failures per category for each arm
  failure_transitions.csv  base -> lora, per category: fixed by LoRA, still failing, introduced by LoRA
  failures_<arm>.csv       one row per failed request
  failure_examples.md      the first 12 failures of each arm with full agent traces, for reading by hand
"""
import argparse
import csv
import json
import os

import agent_core as core

ARMS = ["base", "base_prompted", "lora"]
HERE = os.path.dirname(os.path.abspath(__file__))


def _trace_text(p):
    lines = [f"**{p['id']}** ({p['category']}, failure: `{p['score']['category']}`)", "",
             f"- request: {p['request']}",
             f"- expected calls: `{json.dumps(p['expected_calls'])}`",
             f"- reference: {p['reference']}"]
    for i, t in enumerate(p["trace"]["turns"]):
        raw = t["raw"].replace("\n", " ")
        lines.append(f"- model turn {i + 1}: `{raw[:300]}`" + (" (malformed)" if t["malformed"] else ""))
        for c, r in zip(t["calls"], t["results"]):
            lines.append(f"  - executed {c['name']}({json.dumps(c['arguments'])}) -> `{json.dumps(r)}`")
    if p["trace"]["hit_max_steps"]:
        lines.append("- hit the step limit")
    return "\n".join(lines)


def analyze(out_dir, n_examples=12):
    preds = {}
    for arm in ARMS:
        path = os.path.join(out_dir, f"preds_{arm}.jsonl")
        if os.path.exists(path):
            preds[arm] = {p["id"]: p for p in core.load_jsonl(path)}
    if not preds:
        print("no predictions in", out_dir)
        return
    cats = list(core.FAILURE_CATEGORIES)

    # counts per category
    counts = {arm: {c: 0 for c in cats} for arm in preds}
    for arm, rows in preds.items():
        for p in rows.values():
            c = p["score"]["category"]
            if c:
                counts[arm][c] += 1
    with open(os.path.join(out_dir, "failure_counts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "description"] + list(preds))
        for c in cats:
            w.writerow([c, core.FAILURE_CATEGORIES[c]] + [counts[a][c] for a in preds])
        w.writerow(["total", ""] + [sum(counts[a].values()) for a in preds])

    print("\nFailures per category (test requests):")
    print(f"{'category':18s}" + "".join(f"{a:>15s}" for a in preds))
    for c in cats:
        if any(counts[a][c] for a in preds):
            print(f"{c:18s}" + "".join(f"{counts[a][c]:15d}" for a in preds))
    print(f"{'total':18s}" + "".join(f"{sum(counts[a].values()):15d}" for a in preds))

    # transitions base -> lora
    if "base" in preds and "lora" in preds:
        trans = {c: {"fixed": 0, "still_failing": 0, "introduced": 0} for c in cats}
        moved = {}
        for i, b in preds["base"].items():
            bc, lc = b["score"]["category"], preds["lora"][i]["score"]["category"]
            if bc and not lc:
                trans[bc]["fixed"] += 1
            elif bc and lc:
                trans[bc]["still_failing"] += 1
                if bc != lc:
                    moved[(bc, lc)] = moved.get((bc, lc), 0) + 1
            elif lc:
                trans[lc]["introduced"] += 1
        with open(os.path.join(out_dir, "failure_transitions.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["base_category", "fixed_by_lora", "still_failing", "introduced_by_lora"])
            for c in cats:
                w.writerow([c, trans[c]["fixed"], trans[c]["still_failing"], trans[c]["introduced"]])
        print("\nBase -> LoRA, by category (introduced = request passed under base but fails under LoRA):")
        print(f"{'category':18s}{'fixed':>8s}{'still':>8s}{'introduced':>12s}")
        for c in cats:
            t = trans[c]
            if any(t.values()):
                print(f"{c:18s}{t['fixed']:8d}{t['still_failing']:8d}{t['introduced']:12d}")
        if moved:
            print("still failing but with a different category: "
                  + ", ".join(f"{a}->{b} ({n})" for (a, b), n in sorted(moved.items())))

    # per-arm failure lists and hand-reading examples
    md = ["# Failure examples", "",
          "First failures of each arm, with the full agent trace. Categories are in `agent_core.FAILURE_CATEGORIES`.", ""]
    for arm, rows in preds.items():
        failed = [p for p in rows.values() if p["score"]["category"]]
        with open(os.path.join(out_dir, f"failures_{arm}.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "category", "failure", "request", "final_answer"])
            for p in failed:
                w.writerow([p["id"], p["category"], p["score"]["category"], p["request"], p["trace"]["final"]])
        md += [f"## {arm} ({len(failed)} failed of {len(rows)})", ""]
        # spread the examples over failure categories, so one category does not crowd out the others
        by_cat = {}
        for p in failed:
            by_cat.setdefault(p["score"]["category"], []).append(p)
        picked = []
        while len(picked) < min(n_examples, len(failed)):
            for c in list(by_cat):
                if by_cat[c] and len(picked) < n_examples:
                    picked.append(by_cat[c].pop(0))
        md += [_trace_text(p) + "\n" for p in picked]
    with open(os.path.join(out_dir, "failure_examples.md"), "w") as f:
        f.write("\n".join(md))
    print(f"\nwrote failure_counts.csv, failure_transitions.csv, failures_<arm>.csv, failure_examples.md -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(HERE, "outputs", "part2_tool_agent"))
    analyze(ap.parse_args().out_dir)
