"""
Knowledge Base Indexing Pipeline
=================================
Loads historical anomaly reports and operational runbooks from JSON files,
intelligently chunks them by logical section, embeds them using Sentence-BERT
(all-MiniLM-L6-v2), and upserts the resulting vectors into a Qdrant collection.

Supports incremental indexing by skipping documents that have already been
indexed (content-hash deduplication), so repeated runs are safe and efficient.

Usage:
    python indexer.py                    # Index with default settings
    python indexer.py --reset            # Drop and recreate the collection first
    python indexer.py --qdrant-url http://localhost:6333
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator

from sentence_transformers import SentenceTransformer
from tqdm import tqdm

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
except ImportError as exc:
    raise ImportError(
        "qdrant-client is required. Install it with: pip install qdrant-client"
    ) from exc

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

KNOWLEDGE_BASE_DIR = Path(__file__).parent
REPORTS_FILE = KNOWLEDGE_BASE_DIR / "sample_reports.json"
RUNBOOKS_FILE = KNOWLEDGE_BASE_DIR / "runbooks.json"

COLLECTION_NAME = "anomaly_knowledge_base"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384          # Output dimension of all-MiniLM-L6-v2
DEFAULT_QDRANT_URL = "http://localhost:6333"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("knowledge_base.indexer")


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class DocumentChunk:
    """
    A single chunk of text ready for embedding and indexing.

    Attributes
    ----------
    chunk_id     : Stable unique identifier derived from content hash.
    source       : Source file name (e.g. 'sample_reports.json').
    doc_id       : Identifier of the parent document (e.g. report id).
    section      : Logical section name within the document.
    text         : The raw text content of the chunk.
    metadata     : Arbitrary key-value metadata for filtering and display.
    content_hash : SHA-256 hash of ``text`` — used for deduplication.
    """

    chunk_id: str
    source: str
    doc_id: str
    section: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    content_hash: str = field(init=False)

    def __post_init__(self) -> None:
        self.content_hash = hashlib.sha256(self.text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Chunking helpers
# ---------------------------------------------------------------------------

def _join(*parts: str, sep: str = "\n") -> str:
    """Join non-empty string parts with *sep*."""
    return sep.join(p for p in parts if p)


def _chunk_report(report: dict[str, Any]) -> list[DocumentChunk]:
    """
    Decompose a single anomaly report into logical chunks.

    Each chunk focuses on a single concern (overview, root-cause, resolution,
    impact, sensors) so that retrieval returns the most relevant slice.

    Parameters
    ----------
    report : dict
        A single entry from ``sample_reports.json``.

    Returns
    -------
    list[DocumentChunk]
        One chunk per logical section of the report.
    """
    doc_id: str = report["id"]
    source = "sample_reports.json"

    base_meta = {
        "doc_id": doc_id,
        "source": source,
        "anomaly_type": report.get("anomaly_type", ""),
        "severity": report.get("severity", ""),
        "sensor_id": report.get("sensor_id", ""),
        "timestamp": report.get("timestamp", ""),
    }

    chunks: list[DocumentChunk] = []

    # --- Chunk 1: Incident overview (description + type + severity) ----------
    overview_text = _join(
        f"Incident Report ID: {doc_id}",
        f"Timestamp: {report.get('timestamp', '')}",
        f"Sensor: {report.get('sensor_id', '')}",
        f"Anomaly Type: {report.get('anomaly_type', '')}",
        f"Severity: {report.get('severity', '')}",
        f"Description: {report.get('description', '')}",
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_overview",
            source=source,
            doc_id=doc_id,
            section="overview",
            text=overview_text,
            metadata={**base_meta, "section": "overview"},
        )
    )

    # --- Chunk 2: Root cause -------------------------------------------------
    root_cause_text = _join(
        f"Incident Report ID: {doc_id} — Root Cause Analysis",
        f"Anomaly Type: {report.get('anomaly_type', '')} | Severity: {report.get('severity', '')}",
        f"Root Cause: {report.get('root_cause', '')}",
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_root_cause",
            source=source,
            doc_id=doc_id,
            section="root_cause",
            text=root_cause_text,
            metadata={**base_meta, "section": "root_cause"},
        )
    )

    # --- Chunk 3: Resolution -------------------------------------------------
    resolution_text = _join(
        f"Incident Report ID: {doc_id} — Resolution",
        f"Anomaly Type: {report.get('anomaly_type', '')}",
        f"Resolution: {report.get('resolution', '')}",
        f"Duration (minutes): {report.get('duration_minutes', '')}",
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_resolution",
            source=source,
            doc_id=doc_id,
            section="resolution",
            text=resolution_text,
            metadata={**base_meta, "section": "resolution"},
        )
    )

    # --- Chunk 4: Impact + related sensors -----------------------------------
    related = ", ".join(report.get("related_sensors", []))
    impact_text = _join(
        f"Incident Report ID: {doc_id} — Impact and Related Sensors",
        f"Impact: {report.get('impact', '')}",
        f"Related Sensors: {related}",
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_impact",
            source=source,
            doc_id=doc_id,
            section="impact",
            text=impact_text,
            metadata={**base_meta, "section": "impact", "related_sensors": related},
        )
    )

    return chunks


def _chunk_runbook(runbook: dict[str, Any]) -> list[DocumentChunk]:
    """
    Decompose a single runbook into logical chunks.

    Sections: symptoms, diagnostic_steps, resolution_steps,
    escalation_criteria, prevention_measures.

    Parameters
    ----------
    runbook : dict
        A single entry from ``runbooks.json``.

    Returns
    -------
    list[DocumentChunk]
        One chunk per logical section of the runbook.
    """
    doc_id: str = runbook["id"]
    source = "runbooks.json"

    base_meta = {
        "doc_id": doc_id,
        "source": source,
        "anomaly_type": runbook.get("anomaly_type", ""),
        "title": runbook.get("title", ""),
    }

    def _numbered_list(items: list[str]) -> str:
        return "\n".join(f"{i + 1}. {item}" for i, item in enumerate(items))

    chunks: list[DocumentChunk] = []

    # --- Symptoms ------------------------------------------------------------
    symptoms_text = _join(
        f"Runbook: {runbook.get('title', '')} (ID: {doc_id})",
        f"Anomaly Type: {runbook.get('anomaly_type', '')}",
        "Symptoms:",
        _numbered_list(runbook.get("symptoms", [])),
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_symptoms",
            source=source,
            doc_id=doc_id,
            section="symptoms",
            text=symptoms_text,
            metadata={**base_meta, "section": "symptoms"},
        )
    )

    # --- Diagnostic steps ----------------------------------------------------
    diag_text = _join(
        f"Runbook: {runbook.get('title', '')} (ID: {doc_id})",
        f"Anomaly Type: {runbook.get('anomaly_type', '')}",
        "Diagnostic Steps:",
        _numbered_list(runbook.get("diagnostic_steps", [])),
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_diagnostic_steps",
            source=source,
            doc_id=doc_id,
            section="diagnostic_steps",
            text=diag_text,
            metadata={**base_meta, "section": "diagnostic_steps"},
        )
    )

    # --- Resolution steps ----------------------------------------------------
    res_text = _join(
        f"Runbook: {runbook.get('title', '')} (ID: {doc_id})",
        f"Anomaly Type: {runbook.get('anomaly_type', '')}",
        "Resolution Steps:",
        _numbered_list(runbook.get("resolution_steps", [])),
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_resolution_steps",
            source=source,
            doc_id=doc_id,
            section="resolution_steps",
            text=res_text,
            metadata={**base_meta, "section": "resolution_steps"},
        )
    )

    # --- Escalation criteria -------------------------------------------------
    esc_text = _join(
        f"Runbook: {runbook.get('title', '')} (ID: {doc_id})",
        f"Anomaly Type: {runbook.get('anomaly_type', '')}",
        "Escalation Criteria (when to escalate to management or emergency services):",
        _numbered_list(runbook.get("escalation_criteria", [])),
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_escalation",
            source=source,
            doc_id=doc_id,
            section="escalation_criteria",
            text=esc_text,
            metadata={**base_meta, "section": "escalation_criteria"},
        )
    )

    # --- Prevention measures -------------------------------------------------
    prev_text = _join(
        f"Runbook: {runbook.get('title', '')} (ID: {doc_id})",
        f"Anomaly Type: {runbook.get('anomaly_type', '')}",
        "Prevention Measures:",
        _numbered_list(runbook.get("prevention_measures", [])),
    )
    chunks.append(
        DocumentChunk(
            chunk_id=f"{doc_id}_prevention",
            source=source,
            doc_id=doc_id,
            section="prevention_measures",
            text=prev_text,
            metadata={**base_meta, "section": "prevention_measures"},
        )
    )

    return chunks


# ---------------------------------------------------------------------------
# Main Indexer Class
# ---------------------------------------------------------------------------

class KnowledgeBaseIndexer:
    """
    End-to-end pipeline for indexing the anomaly knowledge base into Qdrant.

    Responsibilities
    ----------------
    1. Load raw JSON documents from disk.
    2. Chunk each document into semantically meaningful sections.
    3. Embed each chunk using a local Sentence-BERT model.
    4. Upsert embeddings + metadata into a Qdrant collection.
    5. Skip already-indexed chunks (content-hash deduplication) to support
       incremental updates without re-embedding unchanged content.

    Parameters
    ----------
    qdrant_url    : URL of the running Qdrant instance.
    model_name    : Sentence-Transformers model identifier.
    collection_name : Qdrant collection to upsert into.
    batch_size    : Number of chunks to embed and upsert per batch.
    """

    def __init__(
        self,
        qdrant_url: str = DEFAULT_QDRANT_URL,
        model_name: str = EMBEDDING_MODEL_NAME,
        collection_name: str = COLLECTION_NAME,
        batch_size: int = 32,
    ) -> None:
        self.qdrant_url = qdrant_url
        self.model_name = model_name
        self.collection_name = collection_name
        self.batch_size = batch_size

        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)

        logger.info("Connecting to Qdrant at %s", qdrant_url)
        self._client = QdrantClient(url=qdrant_url, timeout=30)

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def ensure_collection(self, reset: bool = False) -> None:
        """
        Ensure the Qdrant collection exists with the correct configuration.

        Parameters
        ----------
        reset : If *True*, delete the existing collection before recreating it.
                Use this when the embedding model or schema changes.
        """
        existing = [c.name for c in self._client.get_collections().collections]

        if reset and self.collection_name in existing:
            logger.warning("Resetting collection '%s'", self.collection_name)
            self._client.delete_collection(self.collection_name)
            existing.remove(self.collection_name)

        if self.collection_name not in existing:
            logger.info("Creating collection '%s' (dim=%d)", self.collection_name, EMBEDDING_DIM)
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=EMBEDDING_DIM,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            # Create payload index on anomaly_type for fast filtered search
            self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name="anomaly_type",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
            self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name="source",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
            self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name="section",
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
            )
        else:
            logger.info("Collection '%s' already exists — skipping creation.", self.collection_name)

    # ------------------------------------------------------------------
    # Deduplication helpers
    # ------------------------------------------------------------------

    def _get_indexed_hashes(self) -> set[str]:
        """
        Retrieve the set of content hashes already stored in the collection.

        Returns
        -------
        set[str]
            SHA-256 hashes of all previously indexed chunk texts.
        """
        indexed: set[str] = set()
        offset = None

        while True:
            result, next_offset = self._client.scroll(
                collection_name=self.collection_name,
                with_payload=["content_hash"],
                with_vectors=False,
                limit=256,
                offset=offset,
            )
            for point in result:
                if point.payload and "content_hash" in point.payload:
                    indexed.add(point.payload["content_hash"])

            if next_offset is None:
                break
            offset = next_offset

        logger.info("Found %d already-indexed chunks in collection.", len(indexed))
        return indexed

    # ------------------------------------------------------------------
    # Document loading
    # ------------------------------------------------------------------

    def _load_reports(self) -> list[DocumentChunk]:
        """Load and chunk all anomaly incident reports."""
        with REPORTS_FILE.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        chunks: list[DocumentChunk] = []
        for report in data.get("reports", []):
            chunks.extend(_chunk_report(report))

        logger.info("Loaded %d chunks from %s", len(chunks), REPORTS_FILE.name)
        return chunks

    def _load_runbooks(self) -> list[DocumentChunk]:
        """Load and chunk all operational runbooks."""
        with RUNBOOKS_FILE.open("r", encoding="utf-8") as fh:
            data = json.load(fh)

        chunks: list[DocumentChunk] = []
        for runbook in data.get("runbooks", []):
            chunks.extend(_chunk_runbook(runbook))

        logger.info("Loaded %d chunks from %s", len(chunks), RUNBOOKS_FILE.name)
        return chunks

    def _iter_all_chunks(self) -> Generator[DocumentChunk, None, None]:
        """Yield all chunks from all knowledge base sources."""
        yield from self._load_reports()
        yield from self._load_runbooks()

    # ------------------------------------------------------------------
    # Embedding + upsertion
    # ------------------------------------------------------------------

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a batch of text strings using the loaded Sentence-BERT model.

        Parameters
        ----------
        texts : List of text strings to embed.

        Returns
        -------
        list[list[float]]
            A list of embedding vectors (one per input text).
        """
        vectors = self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,   # Cosine similarity works best with L2-normalized vectors
        )
        return [v.tolist() for v in vectors]

    def _upsert_batch(self, chunks: list[DocumentChunk], vectors: list[list[float]]) -> None:
        """
        Upsert a batch of chunks and their embedding vectors into Qdrant.

        Parameters
        ----------
        chunks  : The chunk objects (carry payload metadata).
        vectors : Corresponding embedding vectors.
        """
        points = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            # Use a deterministic integer ID derived from the chunk_id string
            point_id = int(hashlib.md5(chunk.chunk_id.encode()).hexdigest(), 16) % (2**63)
            payload = {
                "chunk_id": chunk.chunk_id,
                "source": chunk.source,
                "doc_id": chunk.doc_id,
                "section": chunk.section,
                "text": chunk.text,
                "content_hash": chunk.content_hash,
                **chunk.metadata,
            }
            points.append(qmodels.PointStruct(id=point_id, vector=vector, payload=payload))

        self._client.upsert(collection_name=self.collection_name, points=points, wait=True)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def index_all(self, reset: bool = False) -> dict[str, int]:
        """
        Run the full indexing pipeline.

        1. Ensure the collection exists.
        2. Fetch already-indexed content hashes.
        3. Load and chunk all documents.
        4. Filter out already-indexed chunks.
        5. Embed and upsert new chunks in batches.

        Parameters
        ----------
        reset : If *True*, drop and recreate the Qdrant collection first.

        Returns
        -------
        dict[str, int]
            Statistics dict with keys: total_chunks, new_chunks, skipped_chunks.
        """
        self.ensure_collection(reset=reset)
        indexed_hashes = self._get_indexed_hashes()

        all_chunks = list(self._iter_all_chunks())
        total_chunks = len(all_chunks)

        new_chunks = [c for c in all_chunks if c.content_hash not in indexed_hashes]
        skipped = total_chunks - len(new_chunks)

        logger.info(
            "Indexing %d new chunks (%d total, %d skipped as already indexed)",
            len(new_chunks),
            total_chunks,
            skipped,
        )

        if not new_chunks:
            logger.info("Nothing to index — knowledge base is up to date.")
            return {"total_chunks": total_chunks, "new_chunks": 0, "skipped_chunks": skipped}

        upserted = 0
        start_time = time.monotonic()

        with tqdm(
            total=len(new_chunks),
            desc="Indexing",
            unit="chunk",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        ) as pbar:
            for batch_start in range(0, len(new_chunks), self.batch_size):
                batch = new_chunks[batch_start : batch_start + self.batch_size]
                texts = [c.text for c in batch]
                vectors = self._embed_batch(texts)
                self._upsert_batch(batch, vectors)
                upserted += len(batch)
                pbar.update(len(batch))

        elapsed = time.monotonic() - start_time
        logger.info(
            "Indexing complete — %d chunks upserted in %.2fs (%.1f chunks/s)",
            upserted,
            elapsed,
            upserted / elapsed if elapsed > 0 else 0,
        )

        return {
            "total_chunks": total_chunks,
            "new_chunks": upserted,
            "skipped_chunks": skipped,
        }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Index anomaly knowledge base into Qdrant",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--qdrant-url",
        default=DEFAULT_QDRANT_URL,
        help="URL of the Qdrant server",
    )
    parser.add_argument(
        "--collection",
        default=COLLECTION_NAME,
        help="Qdrant collection name",
    )
    parser.add_argument(
        "--model",
        default=EMBEDDING_MODEL_NAME,
        help="Sentence-Transformers model identifier",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of chunks to embed per batch",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop and recreate the Qdrant collection before indexing",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the knowledge base indexer."""
    args = parse_args(argv)

    indexer = KnowledgeBaseIndexer(
        qdrant_url=args.qdrant_url,
        model_name=args.model,
        collection_name=args.collection,
        batch_size=args.batch_size,
    )

    try:
        stats = indexer.index_all(reset=args.reset)
        print("\n" + "-" * 50)
        print("  Indexing Summary")
        print(f"  Total chunks in knowledge base : {stats['total_chunks']}")
        print(f"  Newly indexed                  : {stats['new_chunks']}")
        print(f"  Skipped (already indexed)      : {stats['skipped_chunks']}")
        print("-" * 50 + "\n")
    except Exception as exc:
        logger.error("Indexing failed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
