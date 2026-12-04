"""Loads the synthetic record and the LlamaIndex vector indexes (notes filtered per patient; reference snippets).

Budget: the indexes are persisted to INDEX_DIR, so a restart loads them from disk with ZERO embedding calls.
They are rebuilt (and re-embedded) only when notes.json, guidelines.json or EMBED_MODEL change.
Concurrency: indexes are read-only after loading; first-use initialisation is guarded by locks.
"""
import hashlib
import json
import sys
import threading
from dataclasses import dataclass
from typing import Any

from config import DATA_DIR, EMBED_LIMITER, EMBED_MODEL, INDEX_DIR, get_embed_model

_PATIENT_LOCK = threading.Lock()
_STORE_LOCK = threading.Lock()
_PATIENTS: dict | None = None
META_KEYS = ["id", "patient_id", "date", "type"]  # kept as metadata, excluded from embedding and LLM text (as in v2)


def load_patients() -> dict:
    """Cached after first read; treat as read-only (shared across sessions)."""
    global _PATIENTS
    if _PATIENTS is None:
        with _PATIENT_LOCK:
            if _PATIENTS is None:
                _PATIENTS = json.loads((DATA_DIR / "patients.json").read_text(encoding="utf-8"))
    return _PATIENTS


@dataclass
class Store:
    patients: dict
    note_index: Any
    guideline_index: Any


_STORE: Store | None = None


def _fingerprint() -> str:
    h = hashlib.sha256()
    for name in ("notes.json", "guidelines.json"):
        h.update((DATA_DIR / name).read_bytes())
    h.update(EMBED_MODEL.encode())
    return h.hexdigest()


def _index_is_current() -> bool:
    fp = INDEX_DIR / "fingerprint.txt"
    return (fp.exists() and fp.read_text().strip() == _fingerprint()
            and (INDEX_DIR / "notes").exists() and (INDEX_DIR / "guidelines").exists())


def build_store(embed_model=None, force_rebuild: bool = False) -> Store:
    from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
    from llama_index.core.schema import TextNode

    embed_model = embed_model or get_embed_model()
    Settings.embed_model = embed_model  # avoid any fallback to LlamaIndex's default (OpenAI) embedding model

    if not force_rebuild and _index_is_current():
        def load(name):
            return load_index_from_storage(StorageContext.from_defaults(persist_dir=str(INDEX_DIR / name)),
                                           embed_model=embed_model)
        return Store(patients=load_patients(), note_index=load("notes"), guideline_index=load("guidelines"))

    notes = json.loads((DATA_DIR / "notes.json").read_text(encoding="utf-8"))
    guides = json.loads((DATA_DIR / "guidelines.json").read_text(encoding="utf-8"))
    note_nodes = [
        TextNode(text=n["text"], id_=f"note-{i}",
                 metadata={"id": f"NOTE:{n['date']}", "patient_id": n["patient_id"], "date": n["date"], "type": n["type"]},
                 excluded_embed_metadata_keys=META_KEYS, excluded_llm_metadata_keys=META_KEYS)
        for i, n in enumerate(notes)
    ]
    guide_nodes = [
        TextNode(text=f"{g['title']}: {g['text']}", id_=f"gl-{g['id']}", metadata={"id": f"GL:{g['id']}"},
                 excluded_embed_metadata_keys=META_KEYS, excluded_llm_metadata_keys=META_KEYS)
        for g in guides
    ]
    note_index = VectorStoreIndex(note_nodes, embed_model=embed_model)        # embedding API calls happen here
    guide_index = VectorStoreIndex(guide_nodes, embed_model=embed_model)
    try:  # persist so the next start needs no embedding calls (may fail on a read-only filesystem)
        INDEX_DIR.mkdir(parents=True, exist_ok=True)
        note_index.storage_context.persist(persist_dir=str(INDEX_DIR / "notes"))
        guide_index.storage_context.persist(persist_dir=str(INDEX_DIR / "guidelines"))
        (INDEX_DIR / "fingerprint.txt").write_text(_fingerprint())
    except Exception as e:
        print(f"could not persist index: {type(e).__name__}")
    return Store(patients=load_patients(), note_index=note_index, guideline_index=guide_index)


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


# ---- retrieval (the only place that touches LlamaIndex retrievers) ---------------------------------
def retrieve_notes(patient_id: str, query: str, k: int) -> list[tuple[dict, str]]:
    """Top-k notes for ONE patient: [(metadata, text)]. Isolation has two layers: a metadata filter in the vector
    store, and a post-filter here in case a store ever ignored the filter (recall may drop, privacy cannot)."""
    from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters

    flt = MetadataFilters(filters=[MetadataFilter(key="patient_id", value=patient_id, operator=FilterOperator.EQ)])
    EMBED_LIMITER.acquire()  # one query-embedding API call
    nodes = get_store().note_index.as_retriever(similarity_top_k=k, filters=flt).retrieve(query)
    return [(dict(n.node.metadata), n.node.get_content()) for n in nodes
            if n.node.metadata.get("patient_id") == patient_id]


def retrieve_guidelines(query: str, k: int) -> list[tuple[dict, str]]:
    EMBED_LIMITER.acquire()
    nodes = get_store().guideline_index.as_retriever(similarity_top_k=k).retrieve(query)
    return [(dict(n.node.metadata), n.node.get_content()) for n in nodes]


if __name__ == "__main__":  # python data_store.py [--rebuild]  -> build/persist the indexes once, ahead of time
    s = build_store(force_rebuild="--rebuild" in sys.argv)
    print(f"notes: {len(s.note_index.docstore.docs)}  guidelines: {len(s.guideline_index.docstore.docs)}  "
          f"index dir: {INDEX_DIR}")
