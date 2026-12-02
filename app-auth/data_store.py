
"""Loads the synthetic record and builds vector indexes for notes (patient-filtered) and reference snippets.

Concurrency: the record and indexes are built once per process and are READ-ONLY afterwards, so many user
sessions can share them safely. Lazy initialisation is guarded by locks so two simultaneous first requests
cannot build (and pay to embed) the indexes twice.
"""
import json
import threading
from dataclasses import dataclass

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore


import os, sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR, get_embeddings


_PATIENT_LOCK = threading.Lock()
_STORE_LOCK = threading.Lock()
_PATIENTS: dict | None = None


def load_patients() -> dict:
    """Cached after first read. Treat the returned dict as read-only (it is shared across sessions)."""
    global _PATIENTS
    if _PATIENTS is None:
        with _PATIENT_LOCK:
            if _PATIENTS is None:
                _PATIENTS = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
    return _PATIENTS


@dataclass
class Store:
    patients: dict
    note_index: InMemoryVectorStore
    guideline_index: InMemoryVectorStore


_STORE: Store | None = None


def build_store(embeddings=None) -> Store:
    embeddings = embeddings or get_embeddings()
    notes = json.loads((DATA_DIR / "notes.json").read_text(encoding="utf-8"))
    guides = json.loads((DATA_DIR / "guidelines.json").read_text(encoding="utf-8"))
    note_docs = [
        Document(page_content=n["text"],
                 metadata={"id": f"NOTE:{n['date']}", "patient_id": n["patient_id"], "date": n["date"], "type": n["type"]})
        for n in notes
    ]
    guide_docs = [Document(page_content=f"{g['title']}: {g['text']}", metadata={"id": f"GL:{g['id']}"}) for g in guides]
    return Store(
        patients=load_patients(),
        note_index=InMemoryVectorStore.from_documents(note_docs, embeddings),
        guideline_index=InMemoryVectorStore.from_documents(guide_docs, embeddings),
    )


def get_store() -> Store:
    global _STORE
    if _STORE is None:
        with _STORE_LOCK:
            if _STORE is None:  # double-checked: only the first caller builds
                _STORE = build_store()
    return _STORE


def set_store(store: Store | None) -> None:
    global _STORE
    with _STORE_LOCK:
        _STORE = store