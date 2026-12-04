
"""Latency / behaviour benchmark for the clinical agent. Synthetic data only; stores no answers.

Run each version in its OWN process (the apps share flat module names like agent.py and config.py, so two
versions in one process would silently mix):

  LANGSMITH_TRACING=false AUTH_REQUIRED=false PYTHONPATH=auth-app \\
      python evals/benchmark.py run --app-dir auth-app --label v2 --n 3
  LANGSMITH_TRACING=false AUTH_REQUIRED=false PYTHONPATH=llamaindex-app \\
      python evals/benchmark.py run --app-dir llamaindex-app --label v3 --n 3
  python evals/benchmark.py compare evals/results/v2.json evals/results/v3.json

Primary latency is wall-clock time measured HERE around run_agent(), so it is comparable across versions even if
each version computes its own internal timings differently.
"""
import argparse
import json
import math
import platform
import random
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pct(values, p):
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)] if s else None


def med(values):
    return statistics.median(values) if values else None


def mean(values):
    return statistics.fmean(values) if values else None


# ------------------------------------------------------------------------------------------- run
def cmd_run(a):
    import importlib

    app_dir = Path(a.app_dir).resolve()
    t_imp = time.perf_counter()
    mods = {n: importlib.import_module(n) for n in ("config", "data_store", "tools", "safety", "agent")}
    for name, m in mods.items():
        if Path(m.__file__).resolve().parent != app_dir:
            sys.exit(f"'{name}' was loaded from {m.__file__}, not from {app_dir}.\n"
                     f"Set PYTHONPATH so ONLY {app_dir} provides these modules, then retry.")
    config, data_store, agent = mods["config"], mods["data_store"], mods["agent"]
    if getattr(config, "AUTH_REQUIRED", False):
        sys.exit("Set AUTH_REQUIRED=false for benchmarking (auth overhead is identical across versions).")
    import_s = time.perf_counter() - t_imp

    t0 = time.perf_counter()
    data_store.get_store()          # indexes (embedding calls happen here if the index is not persisted)
    graph = agent.build_agent()
    cold_s = time.perf_counter() - t0

    questions = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    rng, runs = random.Random(a.seed), []
    for rep in range(a.n):
        order = questions[:]
        rng.shuffle(order)          # same seed -> same order for both versions; avoids position effects
        for q in order:
            rec = {"rep": rep, "patient_id": q["patient_id"], "question": q["question"]}
            t = time.perf_counter()
            try:
                res = agent.run_agent(graph, q["question"], q["patient_id"], tags=["benchmark", a.label])
                rec.update(ok=True, status=res.get("status"), abstained=bool(res.get("abstained")),
                           llm_steps=res.get("llm_steps"), revisions=res.get("revisions"),
                           n_tools=len(res.get("tools_called", [])), n_flags=len(res.get("flags", [])),
                           queue_wait_s=res.get("queue_wait_s"), agent_latency_s=res.get("latency_s"))
            except Exception as e:  # keep going: errors and rate limits ARE part of the result
                text = repr(e)
                rec.update(ok=False, error=type(e).__name__,
                           rate_limited=any(k in text for k in ("429", "RESOURCE_EXHAUSTED", "quota")))
            rec["wall_s"] = round(time.perf_counter() - t, 3)
            runs.append(rec)
            print(f"[{a.label}] rep {rep + 1}/{a.n} {q['patient_id']} {rec['wall_s']}s "
                  f"{'ok' if rec['ok'] else 'ERROR ' + rec['error']}", flush=True)
            time.sleep(a.pause)

    out = {"label": a.label, "app_dir": str(app_dir), "agent_file": mods["agent"].__file__,
           "python": platform.python_version(), "import_s": round(import_s, 2), "cold_start_s": round(cold_s, 2),
           "config": {k: getattr(config, k, None) for k in
                      ("CHAT_MODEL", "EMBED_MODEL", "CHAT_RPM", "MAX_AGENT_STEPS", "MAX_REVISIONS", "MAX_CONCURRENT_RUNS")},
           "n_per_question": a.n, "seed": a.seed, "runs": runs}
    path = Path(a.out or HERE / "results" / f"{a.label}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"saved {path}")


# --------------------------------------------------------------------------------------- compare
def summarize(d):
    runs = d["runs"]
    ok = [r for r in runs if r.get("ok")]
    walls = [r["wall_s"] for r in ok]
    steps = [r["llm_steps"] for r in ok if r.get("llm_steps")]
    per_step = [r["wall_s"] / r["llm_steps"] for r in ok if r.get("llm_steps")]
    status = {}
    for r in ok:
        status[r["status"]] = status.get(r["status"], 0) + 1
    return {
        "runs": len(runs), "errors": len(runs) - len(ok), "rate_limited": sum(1 for r in runs if r.get("rate_limited")),
        "wall_med": med(walls), "wall_p95": pct(walls, 95), "wall_max": max(walls, default=None),
        "step_mean": mean(steps), "sec_per_step": med(per_step),
        "tools_mean": mean([r["n_tools"] for r in ok]), "rev_mean": mean([r["revisions"] or 0 for r in ok]),
        "verified": status.get("ok", 0) / len(ok) if ok else None,
        "abstain": mean([1.0 if r["abstained"] else 0.0 for r in ok]),
        "queue_med": med([r["queue_wait_s"] for r in ok if r.get("queue_wait_s") is not None]),
        "cold": d["cold_start_s"], "status": status,
    }


def f(x, nd=2, pct_=False):
    if x is None:
        return "n/a"
    return f"{x * 100:.0f}%" if pct_ else f"{x:.{nd}f}"


def cmd_compare(a):
    data = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.files]
    sums = [summarize(d) for d in data]
    labels = [d["label"] for d in data]
    rows = [
        ("runs (errors / rate-limited)", lambda s: f"{s['runs']} ({s['errors']} / {s['rate_limited']})"),
        ("wall time median (s)", lambda s: f(s["wall_med"])),
        ("wall time p95 (s)", lambda s: f(s["wall_p95"])),
        ("wall time max (s)", lambda s: f(s["wall_max"])),
        ("LLM calls per question (mean)", lambda s: f(s["step_mean"])),
        ("seconds per LLM call (median)", lambda s: f(s["sec_per_step"])),
        ("tool calls per question (mean)", lambda s: f(s["tools_mean"])),
        ("verifier revisions (mean)", lambda s: f(s["rev_mean"])),
        ("queue wait median (s)", lambda s: f(s["queue_med"])),
        ("verified ('ok') share", lambda s: f(s["verified"], pct_=True)),
        ("abstention share", lambda s: f(s["abstain"], pct_=True)),
        ("cold start (s)", lambda s: f(s["cold"])),
    ]
    print("| metric | " + " | ".join(labels) + " |")
    print("| :-- |" + " --: |" * len(labels))
    for name, fn in rows:
        print(f"| {name} | " + " | ".join(fn(s) for s in sums) + " |")

    print("\nPer-question median wall time (s):")
    qs = sorted({(r["patient_id"], r["question"]) for d in data for r in d["runs"]})
    for pid, q in qs:
        cells = []
        for d in data:
            w = [r["wall_s"] for r in d["runs"] if r.get("ok") and r["patient_id"] == pid and r["question"] == q]
            cells.append(f(med(w)))
        print(f"  {pid} {q[:60]:<60} " + "  ".join(cells))

    print("\nChecks:")
    cfgs = [d["config"] for d in data]
    for k in cfgs[0]:
        vals = {json.dumps(c.get(k)) for c in cfgs}
        if len(vals) > 1:
            print(f"  ! config differs for {k}: {[c.get(k) for c in cfgs]} -> latency is not like-for-like")
    for d, s in zip(data, sums):
        rpm = d["config"].get("CHAT_RPM")
        interval = 60 / rpm if rpm else None
        if interval and s["sec_per_step"] and 0.9 * interval <= s["sec_per_step"] <= 1.5 * interval:
            print(f"  ! {d['label']}: seconds per LLM call (~{s['sec_per_step']:.1f}s) is about one rate-limit "
                  f"interval ({interval:.1f}s at {rpm} RPM): the limiter probably dominates latency")
        print(f"  {d['label']}: n={d['n_per_question']} per question, agent loaded from {d['agent_file']}")
    print("  Small n: treat differences within the min-max spread as noise. 'verified' means the checks passed, "
          "not that the answer is clinically correct: use RAGAS or gold answers for quality.")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--app-dir", required=True, help="folder of the version under test (must be on PYTHONPATH)")
    r.add_argument("--label", required=True)
    r.add_argument("--n", type=int, default=3, help="repeats per question")
    r.add_argument("--pause", type=float, default=0.0, help="seconds to sleep between questions")
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--questions", default=str(HERE / "questions.json"))
    r.add_argument("--out")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("files", nargs="+")
    c.set_defaults(fn=cmd_compare)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()