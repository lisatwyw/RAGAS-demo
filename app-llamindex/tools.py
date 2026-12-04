"""Agent tools for the LlamaIndex version.

Every tool returns lines like '[LAB:eGFR:2026-01-22] ...' so answers can cite verifiable evidence ids.

Patient scoping: LlamaIndex has no InjectedToolArg, so `make_tools(patient_id, sink)` BINDS the patient in a closure.
The tool functions the model sees have no patient_id parameter at all, so it cannot read another patient's record
even if prompted to. A new tool set (and a new RunSink) is built for every request.
"""
import re
import threading
from datetime import date
from typing import Optional

from data_store import get_store, retrieve_guidelines, retrieve_notes

EVIDENCE_RE = re.compile(r"^\[((?:LAB|MED|COND|NOTE|GL):[^\]]+)\]\s*(.*)$", re.MULTILINE)
CITE_RE = re.compile(r"\[((?:LAB|MED|COND|NOTE|GL):[^\]]+)\]")
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")

ALIASES = {
    "egfr": "eGFR", "gfr": "eGFR", "kidney function": "eGFR", "renal function": "eGFR",
    "hba1c": "HbA1c", "a1c": "HbA1c", "glycated hemoglobin": "HbA1c", "hemoglobin a1c": "HbA1c",
    "potassium": "Potassium", "k": "Potassium", "creatinine": "Creatinine", "bnp": "BNP",
    "tsh": "TSH", "weight": "Weight", "sbp": "SBP", "systolic": "SBP", "systolic blood pressure": "SBP",
    "dbp": "DBP", "diastolic": "DBP", "diastolic blood pressure": "DBP", "blood pressure": "SBP",
    "lvef": "LVEF", "ejection fraction": "LVEF",
}


class RunSink:
    """Per-run collector (replaces the graph state of v2): evidence ids, raw tool text, tool names and trace."""

    def __init__(self):
        self.evidence: dict = {}
        self.tool_text: str = ""
        self.tools_called: list = []
        self.trace: list = []
        self._lock = threading.Lock()

    def add(self, tool: str, args: dict, content: str) -> None:
        with self._lock:
            self.tools_called.append(tool)
            self.trace.append({"tool": tool, "args": args})
            for eid, text in EVIDENCE_RE.findall(content):
                self.evidence[eid] = text
            self.tool_text += "\n" + content


# ---- plain functions (same logic as v2, patient_id explicit) ------------------------------------------
def _patient(patient_id: str) -> dict:
    p = get_store().patients.get(patient_id)
    if not p:
        raise ValueError(f"unknown patient {patient_id}")
    return p


def _years(d: str) -> float:
    return date.fromisoformat(d).toordinal() / 365.25


def _slope(points: list) -> float | None:
    """Least-squares slope in units per year."""
    if len(points) < 2:
        return None
    xs = [_years(d) for d, _ in points]
    ys = [v for _, v in points]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return None if den == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def lab_trend(patient_id: str, test: str, start_date: str | None = None, end_date: str | None = None) -> str:
    obs = _patient(patient_id)["observations"]
    name = ALIASES.get(test.strip().lower(), test.strip())
    key = next((k for k in obs if k.lower() == name.lower()), None)
    if key is None:
        return f"No test named '{test}' in this patient's record. Available tests: {', '.join(sorted(obs))}."
    for d in (start_date, end_date):
        if d and not ISO.match(d):
            return "Invalid date; use ISO format YYYY-MM-DD."
    pts = [(d, v) for d, v in obs[key]["values"]
           if (not start_date or d >= start_date) and (not end_date or d <= end_date)]
    if not pts:
        return f"No {key} results in the requested date range."
    unit = obs[key]["unit"]
    lines = [f"{key} ({unit}): {len(pts)} result(s) from {pts[0][0]} to {pts[-1][0]}"]
    lines += [f"[LAB:{key}:{d}] {key} {v} {unit} on {d}" for d, v in pts]
    if len(pts) >= 2:
        (d0, v0), (d1, v1) = pts[0], pts[-1]
        change = round(v1 - v0, 2)
        pct = f"{(v1 - v0) / v0 * 100:+.1f}%" if v0 else "n/a"
        slope = _slope(pts)
        direction = "stable" if abs(change) < 1e-9 else ("increasing" if change > 0 else "decreasing")
        span_days = (date.fromisoformat(d1) - date.fromisoformat(d0)).days
        rate = f"; trend {slope:+.2f} {unit} per year" if slope is not None and span_days >= 365 else ""
        lines.append(f"Summary: first {v0} ({d0}), last {v1} ({d1}); change {change:+g} ({pct}){rate}; overall {direction}.")
    return "\n".join(lines)


def medication_history(patient_id: str, drug: str | None = None) -> str:
    meds = _patient(patient_id)["medications"]
    if drug:
        meds = [m for m in meds if drug.strip().lower() in m["name"].lower()]
    if not meds:
        return f"No medication matching '{drug}' in this patient's record."
    out = []
    for m in sorted(meds, key=lambda m: (m["name"], m["start"])):
        stop = f"stopped {m['stop']}" if m["stop"] else "ongoing"
        out.append(f"[MED:{m['name']}:{m['start']}] {m['name']} {m['dose']}, started {m['start']}, {stop} ({m['reason']})")
    return "\n".join(out)


def conditions(patient_id: str) -> str:
    out = []
    for c in _patient(patient_id)["conditions"]:
        slug = re.sub(r"[^a-z0-9]+", "-", c["name"].lower()).strip("-")
        out.append(f"[COND:{slug}] {c['name']}, documented {c['date']} ({c['status']})")
    return "\n".join(out)


def notes_search(patient_id: str, query: str, k: int = 3) -> str:
    k = max(1, min(int(k), 5))
    hits = retrieve_notes(patient_id, query, k)
    if not hits:
        return "No matching notes for this patient."
    return "\n".join(f"[{m['id']}] ({m['type']}) {text}" for m, text in sorted(hits, key=lambda h: h[0]["date"]))


def guideline_search(query: str, k: int = 2) -> str:
    k = max(1, min(int(k), 3))
    hits = retrieve_guidelines(query, k)
    return "\n".join(f"[{m['id']}] {text}" for m, text in hits) or "No matching reference snippets."


# ---- LlamaIndex tool wrappers --------------------------------------------------------------------------
def _run(sink: RunSink, name: str, args: dict, fn) -> str:
    try:
        out = str(fn())
    except Exception as e:  # same behaviour as v2: the model sees the error text, the run continues
        out = f"Tool error: {e}"
    sink.add(name, args, out)
    return out


def make_tools(patient_id: str, sink: RunSink) -> list:
    """Build the tool set for ONE request, bound to ONE patient. Signatures deliberately omit patient_id."""
    from llama_index.core.tools import FunctionTool

    def get_lab_trend(test: str, start_date: Optional[str] = None, end_date: Optional[str] = None) -> str:
        """Get the time series of a lab or vital sign for the current patient, with first/last values, change and
        trend. test: e.g. eGFR, HbA1c, creatinine, potassium, BNP, TSH, weight, SBP, DBP, LVEF.
        start_date / end_date: optional ISO dates YYYY-MM-DD (inclusive)."""
        return _run(sink, "get_lab_trend", {"test": test, "start_date": start_date, "end_date": end_date},
                    lambda: lab_trend(patient_id, test, start_date, end_date))

    def get_medication_history(drug: Optional[str] = None) -> str:
        """List the current patient's medications with doses, start/stop dates and reasons (dose changes are
        separate rows). drug: optional drug name filter (substring match), e.g. 'metformin'."""
        return _run(sink, "get_medication_history", {"drug": drug}, lambda: medication_history(patient_id, drug))

    def get_conditions() -> str:
        """List the current patient's documented conditions (problem list) with dates."""
        return _run(sink, "get_conditions", {}, lambda: conditions(patient_id))

    def search_notes(query: str, k: int = 3) -> str:
        """Semantic search over the current patient's clinical notes (for reasons, context, counselling, plans).
        query: what to look for, e.g. 'why was metformin reduced'. k: number of notes to return (1-5)."""
        return _run(sink, "search_notes", {"query": query, "k": k}, lambda: notes_search(patient_id, query, k))

    def search_guidelines(query: str, k: int = 2) -> str:
        """Search short illustrative reference snippets (general medical knowledge, not patient data).
        query: topic, e.g. 'metformin kidney function'. k: number of snippets to return (1-3)."""
        return _run(sink, "search_guidelines", {"query": query, "k": k}, lambda: guideline_search(query, k))

    fns = [get_lab_trend, get_medication_history, get_conditions, search_notes, search_guidelines]
    return [FunctionTool.from_defaults(fn=f, name=f.__name__, description=f.__doc__) for f in fns]