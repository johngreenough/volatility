"""
Holistic HVAC fault recommendation via RAG.

Pipeline:
  1. extract_signal(...)  → structured JSON describing *why* a point was flagged
                            (per-core z-scores of the deviating features + trend).
  2. retrieve(...)        → top-k KB chunks via hybrid retrieval:
                              - semantic search over a persistent Chroma index
                              - re-ranked with a deterministic symptom-tag prior
  3. recommend(...)       → Claude call with structured tool-use output.

Index management:
  - build_index() chunks KB markdown by section and upserts into Chroma.
  - get_collection() opens an existing persistent index.
  - kb_fingerprint() returns a hash over KB file mtimes for cache invalidation.

Requires: anthropic, chromadb, pyyaml, pandas, numpy, joblib.
ANTHROPIC_API_KEY must be set in the environment for recommend() / run_pipeline().
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. SIGNAL EXTRACTOR
# ============================================================

@dataclass
class FeatureDeviation:
    name: str
    value: float
    baseline_mean: float
    baseline_std: float
    z_score: float
    direction: str  # "high" | "low"


@dataclass
class AlertSignal:
    core_id: str
    timestamp: str
    predicted_label: int | str
    probability: float | None
    iforest_score: float | None
    lstm_ae_score: float | None
    deviating_features: list[FeatureDeviation]
    context: dict
    trend_summary: str = ""

    def to_prompt_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=float)


def extract_signal(
    core_history: pd.DataFrame,
    flagged_idx: int,
    feature_cols: Iterable[str],
    predicted_label,
    *,
    probability: float | None = None,
    iforest_score: float | None = None,
    lstm_ae_score: float | None = None,
    z_threshold: float = 1.5,
    top_n: int = 6,
    context_cols: Iterable[str] = ("ambientTemp_max", "hvacMode"),
) -> AlertSignal:
    """
    Pull the features most deviant at `flagged_idx` vs this core's own baseline.

    `core_history` is the full timeline for ONE core. Baseline is computed over
    label==0 rows when there are enough of them, otherwise over the full history.
    """
    df = core_history.reset_index(drop=True)
    row = df.iloc[flagged_idx]

    if "label" in df.columns and (df["label"] == 0).sum() > 50:
        baseline = df[df["label"] == 0]
    else:
        baseline = df

    deviations: list[FeatureDeviation] = []
    for col in feature_cols:
        if col not in df.columns:
            continue
        val = row.get(col)
        if pd.isna(val):
            continue
        b = baseline[col].astype(float)
        mu, sigma = b.mean(), b.std()
        if not sigma or np.isnan(sigma) or sigma < 1e-9:
            continue
        z = (float(val) - mu) / sigma
        if abs(z) < z_threshold:
            continue
        deviations.append(FeatureDeviation(
            name=col,
            value=float(val),
            baseline_mean=float(mu),
            baseline_std=float(sigma),
            z_score=float(z),
            direction="high" if z > 0 else "low",
        ))

    deviations.sort(key=lambda d: abs(d.z_score), reverse=True)
    deviations = deviations[:top_n]

    trend = _summarize_trend(df, flagged_idx, [d.name for d in deviations])

    ctx = {
        c: (None if c not in row or pd.isna(row[c]) else _coerce(row[c]))
        for c in context_cols
    }

    return AlertSignal(
        core_id=str(row.get("core_id", "")),
        timestamp=str(row.get("timestamp", "")),
        predicted_label=(int(predicted_label)
                         if isinstance(predicted_label, (int, np.integer))
                         else str(predicted_label)),
        probability=float(probability) if probability is not None else None,
        iforest_score=float(iforest_score) if iforest_score is not None else None,
        lstm_ae_score=float(lstm_ae_score) if lstm_ae_score is not None else None,
        deviating_features=deviations,
        context=ctx,
        trend_summary=trend,
    )


def _coerce(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v if isinstance(v, (str, int, float, bool)) else str(v)


def _summarize_trend(df: pd.DataFrame, idx: int, cols: list[str], window: int = 72) -> str:
    """Cheap NL trend summary over the last `window` rows for the top features."""
    start = max(0, idx - window)
    win = df.iloc[start:idx + 1]
    if len(win) < 4:
        return ""
    parts = []
    for c in cols:
        if c not in win.columns:
            continue
        s = win[c].astype(float).dropna()
        if len(s) < 4:
            continue
        slope = np.polyfit(np.arange(len(s)), s.values, 1)[0]
        rng = s.max() - s.min()
        if abs(slope) * len(s) > 0.25 * (rng + 1e-9):
            parts.append(f"{c} {'rising' if slope > 0 else 'falling'}")
    return ", ".join(parts)


# ============================================================
# 2. KNOWLEDGE BASE + RETRIEVER
# ============================================================

FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


@dataclass
class KBDoc:
    path: Path
    fault: str
    metadata: dict
    body: str

    @property
    def symptoms(self) -> list[str]:
        return list(self.metadata.get("symptoms_features", []))

    @property
    def is_fault(self) -> bool:
        """True for fault entries; False for reference/maintenance docs."""
        return "document_type" not in self.metadata and "fault" in self.metadata


def load_kb(kb_dir: str | Path) -> list[KBDoc]:
    """Parse all .md files in kb_dir (recursively) into KBDoc objects.

    Skips files without YAML frontmatter (e.g. the top-level README index).
    Files are organized in subdirs: faults/, maintenance/, reference/.
    """
    import yaml
    kb_dir = Path(kb_dir)
    docs: list[KBDoc] = []
    for path in sorted(kb_dir.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        m = FRONTMATTER_RE.match(text)
        if not m:
            continue
        meta = yaml.safe_load(m.group(1)) or {}
        if meta.get("document_type") == "index":
            continue
        docs.append(KBDoc(
            path=path,
            fault=meta.get("fault", path.stem),
            metadata=meta,
            body=m.group(2).strip(),
        ))
    return docs


def kb_fingerprint(kb_dir: str | Path) -> str:
    """Hash of (relative path, mtime, size) so caches invalidate when the KB changes."""
    kb_dir = Path(kb_dir)
    items = []
    for p in sorted(kb_dir.rglob("*.md")):
        st = p.stat()
        rel = p.relative_to(kb_dir).as_posix()
        items.append(f"{rel}:{int(st.st_mtime)}:{st.st_size}")
    return hashlib.md5("|".join(items).encode()).hexdigest()


# ============================================================
# 2a. CHUNKING + CHROMA INDEX
# ============================================================

DEFAULT_INDEX_DIR = ".chroma_kb"
DEFAULT_COLLECTION = "hvac_kb"

_SECTION_SPLIT_RE = re.compile(r"(?m)^# ")


def _chunk_doc(doc: KBDoc) -> list[dict]:
    """Split a KB doc body into section chunks. Each chunk has {section, text}."""
    parts = _SECTION_SPLIT_RE.split(doc.body)
    chunks: list[dict] = []
    # Preamble (anything before the first '# ' header), if any
    if parts and parts[0].strip():
        chunks.append({"section": "_preamble", "text": parts[0].strip()})
    for p in parts[1:]:
        p = p.strip()
        if not p:
            continue
        head, _, _rest = p.partition("\n")
        chunks.append({"section": head.strip(), "text": p})
    return chunks


def _embedding_fn():
    """Chroma's bundled all-MiniLM-L6-v2 ONNX embedder. Small + local."""
    from chromadb.utils import embedding_functions
    return embedding_functions.DefaultEmbeddingFunction()


def build_index(
    kb_dir: str | Path = "knowledge_base",
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    *,
    rebuild: bool = False,
):
    """
    Build or refresh the Chroma collection from KB markdown files.

    Idempotent: chunk IDs are stable (`{stem}::{section}::{i}`), so calling
    repeatedly upserts updated content without duplicating rows. Use rebuild=True
    to drop and recreate (e.g., after removing a KB file).
    """
    import chromadb

    client = chromadb.PersistentClient(path=str(index_dir))
    if rebuild:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    coll = client.get_or_create_collection(
        name=collection_name,
        embedding_function=_embedding_fn(),
        metadata={"hnsw:space": "cosine"},
    )

    kb = load_kb(kb_dir)
    for doc in kb:
        for i, chunk in enumerate(_chunk_doc(doc)):
            chunk_id = f"{doc.path.stem}::{chunk['section']}::{i}"
            text = f"# {doc.fault} — {chunk['section']}\n\n{chunk['text']}"
            metadata = {
                "source": doc.path.name,
                "fault": doc.fault,
                "section": chunk["section"],
                "severity": str(doc.metadata.get("severity", "")),
                "symptoms": ",".join(doc.metadata.get("symptoms_features", [])),
            }
            coll.upsert(ids=[chunk_id], documents=[text], metadatas=[metadata])
    return coll


def get_collection(
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
):
    """Open an existing persistent Chroma collection."""
    import chromadb
    client = chromadb.PersistentClient(path=str(index_dir))
    return client.get_collection(collection_name, embedding_function=_embedding_fn())


def ensure_index(
    kb_dir: str | Path = "knowledge_base",
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    collection_name: str = DEFAULT_COLLECTION,
):
    """Open the collection if it exists; build it if not."""
    try:
        return get_collection(index_dir, collection_name)
    except Exception:
        return build_index(kb_dir, index_dir, collection_name)


# ============================================================
# 2b. HYBRID RETRIEVAL (semantic + symptom-tag prior)
# ============================================================

def _signal_to_query(signal: AlertSignal) -> str:
    """Build a natural-language query string from the alert signal."""
    parts = [f"Predicted label: {signal.predicted_label}."]
    if signal.deviating_features:
        parts.append("Sensor features deviating from baseline:")
        for d in signal.deviating_features:
            parts.append(f"- {d.name} is {d.direction} (z={d.z_score:.2f})")
    if signal.trend_summary:
        parts.append(f"Recent trend: {signal.trend_summary}.")
    return "\n".join(parts)


def retrieve(
    signal: AlertSignal,
    kb: list[KBDoc],
    *,
    collection=None,
    top_k: int = 4,
    semantic_top_k: int = 12,
    symptom_weight: float = 0.25,
) -> list[KBDoc]:
    """
    Hybrid retrieval:
      1. Semantic top-N from Chroma → aggregate best chunk similarity per source.
      2. Add a symptom-tag prior:
           +2.0 per matched `{feature}_{direction}` tag
           +1.0 per matched feature name (direction-agnostic)
      3. final = max_chunk_similarity + symptom_weight * symptom_score
    """
    if collection is None:
        return _keyword_retrieve(signal, kb, top_k=top_k)

    flagged_tags = {f"{d.name}_{d.direction}" for d in signal.deviating_features}
    flagged_names = {d.name for d in signal.deviating_features}
    # Recommender only cites fault docs; reference/maintenance docs are
    # excluded from retrieval candidates.
    docs_by_source = {d.path.name: d for d in kb if d.is_fault}

    query = _signal_to_query(signal)
    res = collection.query(query_texts=[query], n_results=semantic_top_k)
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]

    by_source: dict[str, float] = {}
    for meta, dist in zip(metas, dists):
        source = meta.get("source")
        if source not in docs_by_source:
            continue
        sim = 1.0 - float(dist)  # cosine distance → similarity
        if sim > by_source.get(source, -1.0):
            by_source[source] = sim

    final_scores: list[tuple[float, KBDoc]] = []
    for source, sim in by_source.items():
        doc = docs_by_source[source]
        symptom_score = 0.0
        for sym in doc.symptoms:
            if sym in flagged_tags:
                symptom_score += 2.0
            elif sym.rsplit("_", 1)[0] in flagged_names:
                symptom_score += 1.0
        final_scores.append((sim + symptom_weight * symptom_score, doc))

    final_scores.sort(key=lambda t: t[0], reverse=True)
    return [d for _, d in final_scores[:top_k]]


def _keyword_retrieve(signal: AlertSignal, kb: list[KBDoc], top_k: int = 4) -> list[KBDoc]:
    """Fallback used when no Chroma collection is supplied."""
    flagged_tags = {f"{d.name}_{d.direction}" for d in signal.deviating_features}
    flagged_names = {d.name for d in signal.deviating_features}
    trend_words = [w for w in signal.trend_summary.lower().split() if len(w) > 3]

    scored: list[tuple[float, KBDoc]] = []
    for doc in kb:
        if not doc.is_fault:
            continue
        score = 0.0
        for sym in doc.symptoms:
            if sym in flagged_tags:
                score += 2.0
            elif sym.rsplit("_", 1)[0] in flagged_names:
                score += 1.0
        body_lower = doc.body.lower()
        for word in trend_words:
            if word in body_lower:
                score += 0.1
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda t: t[0], reverse=True)
    return [d for _, d in scored[:top_k]]


# ============================================================
# 3. LLM CALL
# ============================================================

SYSTEM_PROMPT = """You are an HVAC service-engineering assistant helping field
technicians triage early-warning alerts from a pump monitoring system. You are
given:

  1. A structured "signal" describing why a unit was flagged — predicted label,
     anomaly scores, and the sensor features that deviate from this unit's own
     historical baseline (with z-scores and direction).
  2. Retrieved knowledge-base excerpts about HVAC fault modes.

Produce a holistic recommendation. Ground every claim in the retrieved KB. If
the signal is ambiguous or no KB doc matches well, say so and lower your
confidence. Never invent tools, refrigerant types, or part numbers that are not
in the KB. Cite KB doc filenames in the `citations` field.
"""

RECOMMENDATION_TOOL = {
    "name": "emit_recommendation",
    "description": "Emit a structured fault recommendation for the technician.",
    "input_schema": {
        "type": "object",
        "required": [
            "worth_investigating", "urgency", "likely_fault", "confidence",
            "reasoning", "common_fixes", "tools_required",
            "what_to_check_first", "citations",
        ],
        "properties": {
            "worth_investigating": {"type": "boolean"},
            "urgency": {
                "type": "string",
                "enum": [
                    "low - monitor",
                    "medium - schedule within 2 weeks",
                    "high - schedule within 1 week",
                    "critical - dispatch now",
                ],
            },
            "likely_fault": {"type": "string"},
            "differential_faults": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Other faults consistent with these symptoms, ranked.",
            },
            "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
            "reasoning": {
                "type": "string",
                "description": "Tie the deviating features to the likely fault using the KB.",
            },
            "common_fixes": {"type": "array", "items": {"type": "string"}},
            "tools_required": {"type": "array", "items": {"type": "string"}},
            "estimated_repair_time_hours": {"type": "number"},
            "what_to_check_first": {"type": "string"},
            "citations": {
                "type": "array",
                "items": {"type": "string"},
                "description": "KB filenames (e.g. '01_low_refrigerant_charge.md') cited.",
            },
        },
    },
}


def _build_user_msg(signal: AlertSignal, retrieved: list[KBDoc]) -> str:
    kb_block = "\n\n".join(
        f"## FILE: {doc.path.name}\n"
        f"Fault: {doc.fault}\n"
        f"Severity: {doc.metadata.get('severity', 'unknown')}\n"
        f"Canonical tools: {doc.metadata.get('tools_required', [])}\n\n"
        f"{doc.body}"
        for doc in retrieved
    ) or "(no KB docs matched — answer with low confidence)"

    return (
        "## Alert signal\n```json\n"
        f"{signal.to_prompt_json()}\n```\n\n"
        "## Knowledge base excerpts\n"
        f"{kb_block}\n\n"
        "Emit your recommendation as JSON matching the required schema."
    )


def recommend(
    signal: AlertSignal,
    retrieved: list[KBDoc],
    *,
    model: str = "claude-sonnet-4-6",
    max_tokens: int = 1500,
) -> dict:
    """Route to the right backend based on model name.

    - `ollama:<tag>` (e.g. `ollama:hermes3:8b`)  → local Ollama with JSON-schema-
      constrained decoding. Requires Ollama running and the model pulled.
    - Anything else → Anthropic Claude with forced tool use.
    """
    if model.startswith("ollama:"):
        return _recommend_ollama(signal, retrieved, model=model[len("ollama:"):],
                                 max_tokens=max_tokens)
    return _recommend_anthropic(signal, retrieved, model=model, max_tokens=max_tokens)


def _recommend_anthropic(
    signal: AlertSignal,
    retrieved: list[KBDoc],
    *,
    model: str,
    max_tokens: int,
) -> dict:
    from anthropic import Anthropic
    client = Anthropic()
    user_msg = _build_user_msg(signal, retrieved).replace(
        "as JSON matching the required schema.",
        "via the emit_recommendation tool.",
    )

    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        system=[{
            "type": "text",
            "text": SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }],
        tools=[RECOMMENDATION_TOOL],
        tool_choice={"type": "tool", "name": "emit_recommendation"},
        messages=[{"role": "user", "content": user_msg}],
    )

    for block in resp.content:
        if block.type == "tool_use" and block.name == "emit_recommendation":
            return block.input
    raise RuntimeError("Model did not call emit_recommendation tool.")


def _recommend_ollama(
    signal: AlertSignal,
    retrieved: list[KBDoc],
    *,
    model: str,
    max_tokens: int,
) -> dict:
    """Local Ollama call with JSON-schema-constrained decoding.

    Ollama's `format` parameter accepts a JSON Schema and masks invalid tokens
    at sample time, so the response body is guaranteed to be valid JSON
    matching the schema.
    """
    import ollama

    user_msg = _build_user_msg(signal, retrieved)
    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        format=RECOMMENDATION_TOOL["input_schema"],
        options={
            "temperature": 0.2,
            "num_ctx": 8192,
            "num_predict": max_tokens,
        },
    )
    return json.loads(resp["message"]["content"])


# ============================================================
# 4. PIPELINE
# ============================================================

def run_pipeline(
    core_history: pd.DataFrame,
    flagged_idx: int,
    feature_cols: Iterable[str],
    predicted_label,
    *,
    probability: float | None = None,
    iforest_score: float | None = None,
    lstm_ae_score: float | None = None,
    kb_dir: str | Path = "knowledge_base",
    index_dir: str | Path = DEFAULT_INDEX_DIR,
    collection=None,
    top_k: int = 4,
    model: str = "claude-sonnet-4-6",
) -> dict:
    signal = extract_signal(
        core_history, flagged_idx, feature_cols, predicted_label,
        probability=probability,
        iforest_score=iforest_score,
        lstm_ae_score=lstm_ae_score,
    )
    if collection is None:
        try:
            collection = ensure_index(kb_dir, index_dir)
        except Exception:
            collection = None  # fall back to keyword retrieval
    kb = load_kb(kb_dir)
    retrieved = retrieve(signal, kb, collection=collection, top_k=top_k)
    rec = recommend(signal, retrieved, model=model)
    return {
        "signal": asdict(signal),
        "retrieved": [d.path.name for d in retrieved],
        "recommendation": rec,
    }


# ============================================================
# 5. CLI (smoke test)
# ============================================================

if __name__ == "__main__":
    import argparse

    root = argparse.ArgumentParser(description="HVAC RAG recommender utilities.")
    sub = root.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="Build / rebuild the Chroma KB index.")
    p_idx.add_argument("--kb", default="knowledge_base")
    p_idx.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p_idx.add_argument("--rebuild", action="store_true",
                       help="Drop and recreate the collection.")

    p_rec = sub.add_parser("recommend", help="Run the recommender on one flagged point.")
    p_rec.add_argument("--parquet", required=True, help="Path to final_df_2.parquet")
    p_rec.add_argument("--core-id", required=True)
    p_rec.add_argument("--idx", type=int, required=True, help="Row index within the core slice")
    p_rec.add_argument("--features", default="rf_feature_columns.joblib")
    p_rec.add_argument("--kb", default="knowledge_base")
    p_rec.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    p_rec.add_argument("--label", type=int, default=1)

    args = root.parse_args()

    if args.cmd == "index":
        coll = build_index(args.kb, args.index_dir, rebuild=args.rebuild)
        print(f"Index ready: {coll.count()} chunks at {args.index_dir}")
    elif args.cmd == "recommend":
        df = pd.read_parquet(args.parquet)
        core = df[df["core_id"].astype(str) == args.core_id].reset_index(drop=True)
        feats = joblib.load(args.features)
        out = run_pipeline(
            core, args.idx, feats, predicted_label=args.label,
            kb_dir=args.kb, index_dir=args.index_dir,
        )
        print(json.dumps(out, indent=2, default=str))
