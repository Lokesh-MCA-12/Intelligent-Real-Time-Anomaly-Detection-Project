"""
LangChain RAG Chain for Anomaly Explanation
============================================
Implements the core Retrieval-Augmented Generation (RAG) pipeline that:

1. Accepts a structured anomaly event dict.
2. Retrieves the top-K most semantically similar past incidents and runbook
   sections from the Qdrant vector store.
3. Formats the retrieved context and the anomaly data into a structured prompt.
4. Calls the configured LLM (Claude via Anthropic API, or OpenAI API) to
   generate a structured explanation.
5. Returns a rich response dict including the explanation text, retrieved
   source documents, a confidence estimate, and metadata.

When no LLM API key is available the chain gracefully falls back to a
deterministic, template-based explanation that is still useful to operators.

Supported LLM backends
----------------------
- ``anthropic``  : Uses ``claude-3-5-sonnet-20241022`` (recommended)
- ``openai``     : Uses ``gpt-4o-mini`` by default
- ``fallback``   : Template-based explanation; no API calls

Usage
-----
    from rag_pipeline.chain import AnomalyRAGChain

    chain = AnomalyRAGChain()            # auto-detects available LLM backend
    result = chain.generate_explanation(anomaly_event)
    print(result["explanation"])
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

from sentence_transformers import SentenceTransformer

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models as qmodels
except ImportError as exc:
    raise ImportError(
        "qdrant-client is required. Install it: pip install qdrant-client"
    ) from exc

from .prompts import (
    ANOMALY_EXPLANATION_PROMPT,
    ROOT_CAUSE_ANALYSIS_PROMPT,
    RECOMMENDED_ACTION_PROMPT,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "anomaly_knowledge_base"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
TOP_K_RESULTS = 5

ANTHROPIC_MODEL = "claude-3-5-sonnet-20241022"
OPENAI_MODEL = "gpt-4o-mini"
MAX_TOKENS = 1024
TEMPERATURE = 0.2   # Low temperature for factual, reproducible explanations


# ---------------------------------------------------------------------------
# Data container for a single retrieved document
# ---------------------------------------------------------------------------

@dataclass
class RetrievedDocument:
    """
    A single document chunk retrieved from the Qdrant vector store.

    Attributes
    ----------
    chunk_id    : Unique identifier of the chunk.
    source      : Source file (e.g. 'sample_reports.json').
    doc_id      : Parent document ID (e.g. 'RPT-2024-001').
    section     : Section of the document this chunk covers.
    text        : Raw text content of the chunk.
    score       : Cosine similarity score (0.0–1.0).
    metadata    : Additional payload fields from Qdrant.
    """

    chunk_id: str
    source: str
    doc_id: str
    section: str
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_context_string(self) -> str:
        """Format this document as a readable context block for the prompt."""
        source_label = f"[{self.source} | {self.doc_id} | {self.section}]"
        return f"{source_label}\nSimilarity: {self.score:.3f}\n{self.text}"


# ---------------------------------------------------------------------------
# LLM backend factory
# ---------------------------------------------------------------------------

def _build_llm_backend(backend: str) -> Any | None:
    """
    Instantiate and return an LLM backend, or *None* if unavailable.

    Parameters
    ----------
    backend : 'anthropic', 'openai', or 'auto' (tries anthropic first, then openai).

    Returns
    -------
    An initialised LangChain LLM instance, or None if no key is available.
    """
    if backend in ("anthropic", "auto"):
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if api_key:
            try:
                from langchain_anthropic import ChatAnthropic  # type: ignore
                logger.info("Using Anthropic backend: %s", ANTHROPIC_MODEL)
                return ChatAnthropic(
                    model=ANTHROPIC_MODEL,
                    api_key=api_key,
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                )
            except ImportError:
                logger.warning(
                    "langchain-anthropic is not installed. "
                    "Install it: pip install langchain-anthropic"
                )
        elif backend == "anthropic":
            raise EnvironmentError(
                "ANTHROPIC_API_KEY environment variable is not set. "
                "Set it to use the Anthropic Claude backend."
            )

    if backend in ("openai", "auto"):
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        if api_key:
            try:
                from langchain_openai import ChatOpenAI  # type: ignore
                logger.info("Using OpenAI backend: %s", OPENAI_MODEL)
                return ChatOpenAI(
                    model=OPENAI_MODEL,
                    api_key=api_key,
                    max_tokens=MAX_TOKENS,
                    temperature=TEMPERATURE,
                )
            except ImportError:
                logger.warning(
                    "langchain-openai is not installed. "
                    "Install it: pip install langchain-openai"
                )
        elif backend == "openai":
            raise EnvironmentError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it to use the OpenAI backend."
            )

    logger.warning(
        "No LLM API key found for backend '%s'. Falling back to template-based explanation.",
        backend,
    )
    return None


# ---------------------------------------------------------------------------
# Template-based fallback explanation generator
# ---------------------------------------------------------------------------

def _template_explanation(anomaly_event: dict[str, Any], retrieved_docs: list[RetrievedDocument]) -> str:
    """
    Generate a structured explanation without calling any LLM API.

    Uses deterministic string formatting based on anomaly type and severity.
    This ensures the system remains useful even with no internet/API access.

    Parameters
    ----------
    anomaly_event : The anomaly event dict.
    retrieved_docs : Retrieved similar documents from the knowledge base.

    Returns
    -------
    str
        A structured four-section explanation.
    """
    anomaly_type = anomaly_event.get("anomaly_type", "unknown")
    sensor_id = anomaly_event.get("sensor_id", "unknown sensor")
    severity = anomaly_event.get("severity", "unknown")
    current_value = anomaly_event.get("current_value", "N/A")
    threshold = anomaly_event.get("threshold", "N/A")
    detection_time = anomaly_event.get("detection_time", "N/A")
    duration_seconds = anomaly_event.get("duration_seconds", 0)

    # Build similar incidents section from retrieved docs
    similar_refs = ""
    if retrieved_docs:
        top_doc = retrieved_docs[0]
        similar_refs = (
            f"\nBased on historical incident {top_doc.doc_id}, "
            f"similar {anomaly_type} anomalies on comparable sensors have been resolved "
            "by checking associated control loops and process utilities."
        )

    # Urgency mapping
    urgency_map = {
        "critical": "IMMEDIATE — Take action within 5 minutes. Consider emergency shutdown if the situation worsens.",
        "high":     "HIGH — Take action within 15 minutes. Notify supervisor now.",
        "medium":   "MEDIUM — Investigate within 30 minutes. Monitor for escalation.",
        "low":      "LOW — Investigate during normal operations. Log for review.",
    }
    urgency = urgency_map.get(severity.lower(), "MEDIUM — Investigate promptly.")

    # Type-specific root cause templates
    cause_templates = {
        "spike":       "Sudden spikes typically indicate an abrupt process disturbance such as a valve slam, control loop instability, or upstream process upset. Sensor fault is also possible if only one sensor is affected.",
        "drift":       "Monotonic drift usually indicates a gradual process deviation — common causes include a slow leak, fouling of a heat exchanger, sensor calibration drift, or a partially blocked flow path.",
        "flatline":    "A flatline reading indicates the sensor is no longer updating — most commonly due to a transmitter failure, frozen data acquisition module, or a broken signal cable. The process may be normal.",
        "oscillation": "Periodic oscillations typically originate from control loop instability (poorly tuned PID), valve stiction, or mechanical resonance in rotating equipment.",
    }
    likely_cause = cause_templates.get(
        anomaly_type.lower(),
        "Review recent operational changes and instrument calibration records for the affected sensor.",
    )

    return (
        f"**What happened**: Sensor {sensor_id} has reported a {anomaly_type} anomaly at {detection_time}. "
        f"The measured value of {current_value} has deviated from the normal threshold of {threshold} "
        f"and has been active for {duration_seconds} seconds. Severity is rated as {severity.upper()}.\n\n"
        f"**Why it happened**: {likely_cause}{similar_refs}\n\n"
        f"**What to do**: \n"
        f"1. Verify the reading using a redundant instrument or manual check to rule out a sensor fault.\n"
        f"2. Check the recent process historian for correlated changes in upstream/downstream variables.\n"
        f"3. Review the control loop output for sensor {sensor_id} — verify the controller is responding correctly.\n"
        f"4. Consult the operational runbook for {anomaly_type} anomalies and follow the diagnostic steps.\n"
        f"5. If the reading is confirmed as a real process event, implement the relevant corrective action.\n"
        f"6. Log all actions taken in the shift DCS event log with timestamps.\n\n"
        f"**How urgent**: {urgency}"
    )


# ---------------------------------------------------------------------------
# Core RAG Chain
# ---------------------------------------------------------------------------

class AnomalyRAGChain:
    """
    LangChain RAG chain for industrial anomaly explanation.

    Orchestrates the full retrieve → augment → generate pipeline:
    - Embeds the incoming anomaly event into a query vector.
    - Retrieves the most similar historical incidents and runbook sections
      from Qdrant.
    - Injects the retrieved context into a structured prompt.
    - Calls the configured LLM (or falls back to a template-based response).
    - Returns a structured result dict.

    Parameters
    ----------
    qdrant_url      : URL of the running Qdrant instance.
    collection_name : Qdrant collection that holds the knowledge base.
    embedding_model : Sentence-Transformers model identifier.
    llm_backend     : 'auto', 'anthropic', 'openai', or 'fallback'.
    top_k           : Number of similar documents to retrieve per query.
    """

    def __init__(
        self,
        qdrant_url: str = DEFAULT_QDRANT_URL,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL_NAME,
        llm_backend: str = "auto",
        top_k: int = TOP_K_RESULTS,
    ) -> None:
        self.qdrant_url = qdrant_url
        self.collection_name = collection_name
        self.top_k = top_k
        self._llm_backend_name = llm_backend

        logger.info("Loading embedding model: %s", embedding_model)
        self._embedder = SentenceTransformer(embedding_model)

        logger.info("Connecting to Qdrant at %s", qdrant_url)
        self._qdrant = QdrantClient(url=qdrant_url, timeout=30)

        # LLM is None when no API key is available; we use template fallback
        self._llm: Any | None = None
        if llm_backend != "fallback":
            self._llm = _build_llm_backend(llm_backend)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _anomaly_to_query_text(self, anomaly_event: dict[str, Any]) -> str:
        """
        Convert an anomaly event dict into a free-text query for embedding.

        Concatenates the most semantically relevant fields so the query
        vector captures both the anomaly type and the process context.

        Parameters
        ----------
        anomaly_event : Structured anomaly event dict.

        Returns
        -------
        str
            A natural-language query string.
        """
        parts = [
            f"Anomaly type: {anomaly_event.get('anomaly_type', '')}",
            f"Sensor: {anomaly_event.get('sensor_id', '')}",
            f"Severity: {anomaly_event.get('severity', '')}",
            f"Value: {anomaly_event.get('current_value', '')} (threshold: {anomaly_event.get('threshold', '')})",
            anomaly_event.get("description", ""),
            anomaly_event.get("additional_context", ""),
        ]
        return " | ".join(p for p in parts if p)

    def _format_retrieved_context(self, docs: list[RetrievedDocument]) -> str:
        """
        Render a list of retrieved documents as a formatted prompt context block.

        Parameters
        ----------
        docs : Retrieved document chunks ordered by similarity score (desc).

        Returns
        -------
        str
            Human-readable context string for injection into the prompt.
        """
        if not docs:
            return "No similar historical incidents found in the knowledge base."

        sections = ["### Retrieved Context from Knowledge Base\n"]
        for i, doc in enumerate(docs, start=1):
            sections.append(f"#### Context {i}: {doc.doc_id} — {doc.section}")
            sections.append(doc.to_context_string())
            sections.append("")  # blank line separator
        return "\n".join(sections)

    def _call_llm(self, prompt_template: Any, prompt_inputs: dict[str, str]) -> str:
        """
        Invoke the LLM with a formatted prompt and return the response text.

        Parameters
        ----------
        prompt_template : A LangChain ChatPromptTemplate.
        prompt_inputs   : Dict of input variable values for the template.

        Returns
        -------
        str
            The LLM response content.

        Raises
        ------
        RuntimeError
            If the LLM call fails after exhausting retry logic.
        """
        if self._llm is None:
            raise RuntimeError("No LLM backend configured — use template fallback.")

        chain = prompt_template | self._llm
        response = chain.invoke(prompt_inputs)

        # Handle both string responses and AIMessage objects
        if hasattr(response, "content"):
            return str(response.content)
        return str(response)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve_context(
        self,
        anomaly_event: dict[str, Any],
        filter_by_type: bool = True,
    ) -> list[RetrievedDocument]:
        """
        Retrieve the top-K most similar documents from the Qdrant knowledge base.

        The query is constructed from the anomaly event dict and embedded
        using the same model that was used during indexing. An optional
        filter can restrict results to the same anomaly type for higher
        relevance.

        Parameters
        ----------
        anomaly_event   : Structured anomaly event dict.
        filter_by_type  : If True, first tries to retrieve with an anomaly_type
                          filter; falls back to unfiltered if too few results.

        Returns
        -------
        list[RetrievedDocument]
            Top-K retrieved documents, ordered by similarity score descending.
        """
        query_text = self._anomaly_to_query_text(anomaly_event)
        query_vector = self._embedder.encode(
            query_text,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).tolist()

        anomaly_type = anomaly_event.get("anomaly_type", "")

        # Try type-filtered search first for higher precision
        search_filter = None
        if filter_by_type and anomaly_type:
            search_filter = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="anomaly_type",
                        match=qmodels.MatchValue(value=anomaly_type),
                    )
                ]
            )

        try:
            raw_results = self._qdrant.search(
                collection_name=self.collection_name,
                query_vector=query_vector,
                query_filter=search_filter,
                limit=self.top_k,
                with_payload=True,
            )

            # If filtered search returns too few results, retry without filter
            if len(raw_results) < 2 and filter_by_type:
                logger.debug(
                    "Filtered search returned %d results — retrying without type filter.",
                    len(raw_results),
                )
                raw_results = self._qdrant.search(
                    collection_name=self.collection_name,
                    query_vector=query_vector,
                    limit=self.top_k,
                    with_payload=True,
                )
        except Exception as exc:
            logger.error("Qdrant search failed: %s", exc)
            return []

        docs: list[RetrievedDocument] = []
        for hit in raw_results:
            payload = hit.payload or {}
            docs.append(
                RetrievedDocument(
                    chunk_id=payload.get("chunk_id", str(hit.id)),
                    source=payload.get("source", "unknown"),
                    doc_id=payload.get("doc_id", "unknown"),
                    section=payload.get("section", "unknown"),
                    text=payload.get("text", ""),
                    score=float(hit.score),
                    metadata={k: v for k, v in payload.items() if k not in ("text", "chunk_id")},
                )
            )

        logger.debug("Retrieved %d documents for query.", len(docs))
        return docs

    def generate_explanation(self, anomaly_event: dict[str, Any]) -> dict[str, Any]:
        """
        Generate a structured anomaly explanation using RAG.

        Retrieves context, selects the most appropriate prompt, calls the LLM
        (or falls back to template), and packages the result.

        Parameters
        ----------
        anomaly_event : dict with at minimum:
            - sensor_id (str)
            - anomaly_type (str)
            - severity (str)
            - current_value (str)
            - threshold (str)
            - detection_time (str)
            - duration_seconds (int)
            Optional keys consumed:
            - description, additional_context, process_context, correlated_sensors

        Returns
        -------
        dict with keys:
            - explanation (str): Structured four-section explanation text
            - root_cause_analysis (str): Dedicated RCA output
            - recommended_actions (str): Action-focused output
            - retrieved_docs (list[dict]): Retrieved documents as serialisable dicts
            - sources (list[str]): Source document IDs referenced
            - confidence (float): Estimated confidence 0.0–1.0
            - latency_seconds (float): Total generation time
            - backend_used (str): LLM backend or 'fallback'
            - anomaly_event (dict): Echo of the input event
        """
        start_time = time.monotonic()

        # --- Step 1: Retrieve context ----------------------------------------
        retrieved_docs = self.retrieve_context(anomaly_event)
        context_str = self._format_retrieved_context(retrieved_docs)

        # --- Step 2: Prepare common prompt inputs ----------------------------
        common_inputs = {
            "sensor_id":          str(anomaly_event.get("sensor_id", "UNKNOWN")),
            "anomaly_type":       str(anomaly_event.get("anomaly_type", "unknown")),
            "severity":           str(anomaly_event.get("severity", "medium")),
            "current_value":      str(anomaly_event.get("current_value", "N/A")),
            "threshold":          str(anomaly_event.get("threshold", "N/A")),
            "detection_time":     str(anomaly_event.get("detection_time", "N/A")),
            "duration_seconds":   str(anomaly_event.get("duration_seconds", 0)),
            "retrieved_context":  context_str,
        }

        backend_used = "fallback"
        explanation = ""
        rca = ""
        actions = ""

        # --- Step 3: Generate explanations (LLM or fallback) -----------------
        if self._llm is not None:
            try:
                # Main explanation
                explanation = self._call_llm(
                    ANOMALY_EXPLANATION_PROMPT,
                    {
                        **common_inputs,
                        "additional_context": str(anomaly_event.get("additional_context", "")),
                    },
                )

                # Root cause analysis
                rca = self._call_llm(
                    ROOT_CAUSE_ANALYSIS_PROMPT,
                    {
                        **common_inputs,
                        "process_context":    str(anomaly_event.get("process_context", "")),
                        "correlated_sensors": str(anomaly_event.get("correlated_sensors", "None")),
                    },
                )

                # Recommended actions
                actions = self._call_llm(
                    RECOMMENDED_ACTION_PROMPT,
                    {
                        **common_inputs,
                        "operator_present":  str(anomaly_event.get("operator_present", "yes")),
                        "unit_description":  str(anomaly_event.get("unit_description", "industrial process unit")),
                    },
                )

                backend_used = self._llm_backend_name

            except Exception as exc:
                logger.warning("LLM call failed (%s) — using template fallback.", exc)
                explanation = _template_explanation(anomaly_event, retrieved_docs)
                rca = explanation
                actions = explanation
        else:
            explanation = _template_explanation(anomaly_event, retrieved_docs)
            rca = explanation
            actions = explanation

        # --- Step 4: Compute confidence based on retrieval scores ------------
        confidence = self._estimate_confidence(retrieved_docs, backend_used)

        # --- Step 5: Package result ------------------------------------------
        latency = time.monotonic() - start_time
        sources = list({d.doc_id for d in retrieved_docs})

        return {
            "explanation":          explanation,
            "root_cause_analysis":  rca,
            "recommended_actions":  actions,
            "retrieved_docs":       [
                {
                    "chunk_id": d.chunk_id,
                    "source":   d.source,
                    "doc_id":   d.doc_id,
                    "section":  d.section,
                    "score":    round(d.score, 4),
                    "text":     d.text[:300] + "..." if len(d.text) > 300 else d.text,
                }
                for d in retrieved_docs
            ],
            "sources":         sources,
            "confidence":      round(confidence, 3),
            "latency_seconds": round(latency, 3),
            "backend_used":    backend_used,
            "anomaly_event":   anomaly_event,
        }

    def batch_explain(
        self, anomaly_events: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """
        Generate explanations for a batch of anomaly events.

        Processes events sequentially (not parallel) to avoid rate-limiting
        on LLM APIs. Each result is independent; a failure on one event does
        not abort the batch.

        Parameters
        ----------
        anomaly_events : List of anomaly event dicts (same schema as
                         ``generate_explanation``).

        Returns
        -------
        list[dict]
            One result dict per input event (same order). Events that fail
            will have an 'error' key in their result dict.
        """
        results: list[dict[str, Any]] = []
        total = len(anomaly_events)

        for idx, event in enumerate(anomaly_events, start=1):
            sensor = event.get("sensor_id", "unknown")
            logger.info("Batch processing event %d/%d (sensor=%s)", idx, total, sensor)
            try:
                result = self.generate_explanation(event)
            except Exception as exc:
                logger.error("Failed to explain event %d (%s): %s", idx, sensor, exc)
                result = {
                    "error": str(exc),
                    "anomaly_event": event,
                    "explanation": "",
                    "confidence": 0.0,
                }
            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Confidence estimation
    # ------------------------------------------------------------------

    def _estimate_confidence(
        self,
        retrieved_docs: list[RetrievedDocument],
        backend_used: str,
    ) -> float:
        """
        Estimate explanation confidence based on retrieval quality and backend.

        Heuristic scoring:
        - Retrieval component (60%): Average score of top retrieved docs
        - Backend component (40%): LLM > fallback

        Parameters
        ----------
        retrieved_docs : Retrieved documents from the knowledge base.
        backend_used   : 'anthropic', 'openai', or 'fallback'.

        Returns
        -------
        float
            Confidence estimate in the range [0.0, 1.0].
        """
        # Retrieval quality component
        if retrieved_docs:
            avg_score = sum(d.score for d in retrieved_docs) / len(retrieved_docs)
            retrieval_conf = min(avg_score * 1.2, 1.0)   # scale slightly; cosine scores rarely reach 1.0
        else:
            retrieval_conf = 0.1  # low confidence when no context found

        # Backend quality component
        backend_conf = 0.85 if backend_used in ("anthropic", "openai") else 0.5

        confidence = 0.6 * retrieval_conf + 0.4 * backend_conf
        return max(0.0, min(1.0, confidence))
