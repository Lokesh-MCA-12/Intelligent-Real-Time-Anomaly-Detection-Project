"""
High-Level Anomaly Explanation Service
========================================
Provides ``AnomalyExplainer``, a facade over ``AnomalyRAGChain`` that exposes
a clean, production-ready API for generating structured anomaly explanations.

Key features
------------
- ``explain(anomaly: dict) -> ExplanationResult``  — single-event explanation
- ``ExplanationResult`` dataclass for strongly-typed, JSON-serialisable output
- LRU cache keyed on a stable anomaly fingerprint to avoid redundant LLM calls
- Structured JSON output suitable for REST API consumption
- Comprehensive error handling with informative fallback responses
- Lazy RAG chain initialisation for fast import and test performance

Typical usage
-------------
    from rag_pipeline.explainer import AnomalyExplainer

    explainer = AnomalyExplainer()

    anomaly = {
        "sensor_id":      "TEMP-REACTOR-07",
        "anomaly_type":   "spike",
        "severity":       "critical",
        "current_value":  "412°C",
        "threshold":      "320°C",
        "detection_time": "2024-01-15T03:42:17Z",
        "duration_seconds": 120,
    }

    result = explainer.explain(anomaly)
    print(result.explanation_text)
    print(result.to_json())
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# ExplanationResult dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExplanationResult:
    """
    Structured result of a single anomaly explanation operation.

    All fields are JSON-serialisable for direct API consumption.

    Attributes
    ----------
    explanation_text    : Full four-section explanation (What/Why/What to do/Urgency).
    root_cause          : Extracted or summarised root cause statement.
    recommended_actions : List of numbered action strings for the operator.
    urgency_level       : One of: 'IMMEDIATE', 'HIGH', 'MEDIUM', 'LOW'.
    similar_incidents   : List of similar past incident IDs retrieved from KB.
    confidence_score    : Estimated explanation confidence (0.0–1.0).
    backend_used        : LLM backend or 'fallback'.
    latency_seconds     : Total time taken to generate the explanation.
    anomaly_fingerprint : Stable hash of the input anomaly (for cache keying).
    raw_rag_output      : Full RAG chain output dict (for debugging).
    """

    explanation_text:    str
    root_cause:          str
    recommended_actions: list[str]
    urgency_level:       str
    similar_incidents:   list[str]
    confidence_score:    float
    backend_used:        str
    latency_seconds:     float
    anomaly_fingerprint: str
    raw_rag_output:      dict[str, Any] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """
        Serialise the result to a plain Python dict (JSON-safe).

        Returns
        -------
        dict[str, Any]
            All fields as a nested dict; ``raw_rag_output`` is excluded to
            keep the payload compact for API responses.
        """
        return {
            "explanation_text":    self.explanation_text,
            "root_cause":          self.root_cause,
            "recommended_actions": self.recommended_actions,
            "urgency_level":       self.urgency_level,
            "similar_incidents":   self.similar_incidents,
            "confidence_score":    self.confidence_score,
            "backend_used":        self.backend_used,
            "latency_seconds":     self.latency_seconds,
            "anomaly_fingerprint": self.anomaly_fingerprint,
        }

    def to_json(self, indent: int = 2) -> str:
        """
        Serialise the result to a formatted JSON string.

        Parameters
        ----------
        indent : Number of spaces for JSON indentation.

        Returns
        -------
        str
            Pretty-printed JSON representation.
        """
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @property
    def is_high_confidence(self) -> bool:
        """Return *True* if confidence_score ≥ 0.7."""
        return self.confidence_score >= 0.7

    @property
    def requires_immediate_action(self) -> bool:
        """Return *True* if urgency_level is 'IMMEDIATE' or 'HIGH'."""
        return self.urgency_level in ("IMMEDIATE", "HIGH")


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _extract_urgency(explanation_text: str) -> str:
    """
    Parse the urgency level from the four-section explanation text.

    Looks for the ``**How urgent**:`` section and extracts the first urgency
    keyword found. Defaults to 'MEDIUM' if parsing fails.

    Parameters
    ----------
    explanation_text : Raw explanation string from the LLM or fallback.

    Returns
    -------
    str
        One of: 'IMMEDIATE', 'HIGH', 'MEDIUM', 'LOW'.
    """
    urgency_keywords = ("IMMEDIATE", "HIGH", "MEDIUM", "LOW")
    lower = explanation_text.upper()

    # Try to find the "how urgent" section
    how_urgent_idx = lower.find("HOW URGENT")
    if how_urgent_idx != -1:
        # Look for urgency keyword after the section header
        section_text = lower[how_urgent_idx:]
        for keyword in urgency_keywords:
            if keyword in section_text:
                return keyword

    # Fallback: scan whole text
    for keyword in urgency_keywords:
        if keyword in lower:
            return keyword

    return "MEDIUM"


def _extract_root_cause(rag_output: dict[str, Any]) -> str:
    """
    Extract a concise root cause statement from the RAG output.

    Prefers the dedicated ``root_cause_analysis`` field; falls back to
    parsing the **Why it happened** section of the main explanation.

    Parameters
    ----------
    rag_output : Full result dict from ``AnomalyRAGChain.generate_explanation``.

    Returns
    -------
    str
        Root cause statement (may be a full paragraph).
    """
    rca_text: str = rag_output.get("root_cause_analysis", "")
    if rca_text:
        # Try to extract the "Why it happened" section
        lower = rca_text
        why_idx = lower.find("**Why it happened**")
        if why_idx == -1:
            why_idx = lower.find("Why it happened")
        if why_idx != -1:
            after = rca_text[why_idx:]
            # Take text up to the next bold section header
            next_section = after.find("**", 3)  # skip the opening **
            if next_section != -1:
                # Find the next ** after the section name ends
                content_start = after.find("**:", 0)
                if content_start != -1:
                    content = after[content_start + 3:]
                    next_bold = content.find("**")
                    if next_bold != -1:
                        return content[:next_bold].strip()
                    return content.strip()
        return rca_text[:500]  # Return first 500 chars as summary

    # Fall back to parsing explanation_text
    explanation: str = rag_output.get("explanation", "")
    why_idx = explanation.find("**Why it happened**")
    if why_idx == -1:
        why_idx = explanation.find("Why it happened")
    if why_idx != -1:
        snippet = explanation[why_idx + len("**Why it happened**"):]
        next_section = snippet.find("**What to do**")
        if next_section == -1:
            next_section = snippet.find("**How urgent**")
        if next_section != -1:
            return snippet[:next_section].strip(": \n")
        return snippet[:400].strip(": \n")

    return "Root cause could not be determined from available data."


def _extract_recommended_actions(rag_output: dict[str, Any]) -> list[str]:
    """
    Parse the recommended actions list from the RAG output.

    Looks for numbered steps in the **What to do** section of the
    ``recommended_actions`` field. Falls back to the main explanation.

    Parameters
    ----------
    rag_output : Full result dict from ``AnomalyRAGChain.generate_explanation``.

    Returns
    -------
    list[str]
        List of individual action step strings. Empty list if parsing fails.
    """
    source_text = rag_output.get("recommended_actions", "") or rag_output.get("explanation", "")
    if not source_text:
        return []

    # Find "What to do" section
    lower = source_text
    what_idx = lower.find("**What to do**")
    if what_idx == -1:
        what_idx = lower.find("What to do")
    if what_idx == -1:
        return []

    section = source_text[what_idx:]
    # Take up to the next section header
    next_section = section.find("**How urgent**")
    if next_section == -1:
        next_section = len(section)
    section = section[:next_section]

    # Extract numbered lines
    actions: list[str] = []
    for line in section.split("\n"):
        line = line.strip()
        if line and (
            line[0].isdigit() or line.startswith("-") or line.startswith("•")
        ):
            # Strip leading number/bullet
            cleaned = line.lstrip("0123456789.-•) ").strip()
            if len(cleaned) > 10:  # avoid very short fragments
                actions.append(cleaned)

    return actions[:10]  # cap at 10 actions


def _build_anomaly_fingerprint(anomaly: dict[str, Any]) -> str:
    """
    Build a stable, short fingerprint string for caching.

    The fingerprint is a truncated SHA-256 hash of the JSON-serialised
    anomaly dict (keys sorted for determinism).

    Parameters
    ----------
    anomaly : The input anomaly event dict.

    Returns
    -------
    str
        16-character hex string (first 8 bytes of SHA-256).
    """
    canonical = json.dumps(anomaly, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Fallback result builder
# ---------------------------------------------------------------------------

def _build_fallback_result(anomaly: dict[str, Any], error_msg: str) -> "ExplanationResult":
    """
    Build a minimal ``ExplanationResult`` when the RAG pipeline fails.

    Ensures the service always returns a usable response to the caller.

    Parameters
    ----------
    anomaly   : The input anomaly event dict.
    error_msg : Description of the error that triggered the fallback.

    Returns
    -------
    ExplanationResult
        A minimal but valid result with low confidence.
    """
    sensor = anomaly.get("sensor_id", "unknown")
    atype  = anomaly.get("anomaly_type", "unknown")
    sev    = anomaly.get("severity", "unknown")
    urgency_map = {"critical": "IMMEDIATE", "high": "HIGH", "medium": "MEDIUM", "low": "LOW"}
    urgency = urgency_map.get(str(sev).lower(), "MEDIUM")

    explanation = (
        f"**What happened**: A {atype} anomaly was detected on sensor {sensor} "
        f"(severity: {sev.upper()}).\n\n"
        f"**Why it happened**: Automated analysis could not be completed "
        f"({error_msg}). Manual investigation is required.\n\n"
        f"**What to do**:\n"
        f"1. Check sensor {sensor} immediately using physical inspection or a portable instrument.\n"
        f"2. Consult the relevant operational runbook for {atype} anomalies.\n"
        f"3. Notify the shift supervisor of this unanalysed anomaly.\n"
        f"4. Log all observations in the DCS event log.\n\n"
        f"**How urgent**: {urgency} — Manual investigation required; automated analysis unavailable."
    )

    return ExplanationResult(
        explanation_text=explanation,
        root_cause="Automated analysis unavailable — manual investigation required.",
        recommended_actions=[
            f"Inspect sensor {sensor} physically or with portable instrument.",
            f"Consult operational runbook for {atype} anomalies.",
            "Notify shift supervisor immediately.",
            "Log observations in DCS event log.",
        ],
        urgency_level=urgency,
        similar_incidents=[],
        confidence_score=0.1,
        backend_used="fallback",
        latency_seconds=0.0,
        anomaly_fingerprint=_build_anomaly_fingerprint(anomaly),
    )


# ---------------------------------------------------------------------------
# Main Explainer Service
# ---------------------------------------------------------------------------

class AnomalyExplainer:
    """
    High-level facade over ``AnomalyRAGChain`` for anomaly explanation.

    Provides a clean, stable public API that hides the complexity of the
    underlying RAG pipeline. Adds caching, structured parsing, and
    comprehensive error handling on top of the chain.

    Parameters
    ----------
    qdrant_url      : URL of the running Qdrant instance.
    collection_name : Qdrant collection name for the knowledge base.
    llm_backend     : LLM backend: 'auto', 'anthropic', 'openai', 'fallback'.
    cache_size      : Number of recent explanation results to cache in memory.
    """

    def __init__(
        self,
        qdrant_url: str = "http://localhost:6333",
        collection_name: str = "anomaly_knowledge_base",
        llm_backend: str = "auto",
        cache_size: int = 128,
    ) -> None:
        self._qdrant_url      = qdrant_url
        self._collection_name = collection_name
        self._llm_backend     = llm_backend
        self._cache_size      = cache_size

        # Lazy-initialise the RAG chain to keep import fast
        self._chain: Any | None = None

        # Build the cached explain function — uses the fingerprint as cache key
        self._cached_explain = functools.lru_cache(maxsize=cache_size)(
            self._explain_by_fingerprint
        )

        logger.info(
            "AnomalyExplainer initialised (backend=%s, qdrant=%s, cache_size=%d)",
            llm_backend,
            qdrant_url,
            cache_size,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_chain(self) -> None:
        """Lazily initialise the underlying AnomalyRAGChain."""
        if self._chain is None:
            from .chain import AnomalyRAGChain  # local import to avoid circular deps
            logger.info("Initialising AnomalyRAGChain (lazy init)...")
            self._chain = AnomalyRAGChain(
                qdrant_url=self._qdrant_url,
                collection_name=self._collection_name,
                llm_backend=self._llm_backend,
            )

    def _explain_by_fingerprint(self, fingerprint: str, anomaly_json: str) -> ExplanationResult:
        """
        Internal cached method: calls the RAG chain for a given fingerprinted anomaly.

        The ``fingerprint`` argument is the LRU cache key; ``anomaly_json`` is the
        JSON-serialised anomaly (needed because dicts are not hashable).

        Parameters
        ----------
        fingerprint : 16-char hex fingerprint of the anomaly dict.
        anomaly_json : JSON string of the anomaly dict.

        Returns
        -------
        ExplanationResult
        """
        anomaly: dict[str, Any] = json.loads(anomaly_json)
        self._ensure_chain()
        assert self._chain is not None  # guaranteed by _ensure_chain

        start = time.monotonic()
        rag_output = self._chain.generate_explanation(anomaly)
        latency = time.monotonic() - start

        # Parse structured fields from the RAG output
        explanation_text = rag_output.get("explanation", "")
        urgency = _extract_urgency(explanation_text)
        root_cause = _extract_root_cause(rag_output)
        actions = _extract_recommended_actions(rag_output)
        similar = rag_output.get("sources", [])
        confidence = rag_output.get("confidence", 0.5)
        backend = rag_output.get("backend_used", "fallback")

        return ExplanationResult(
            explanation_text=explanation_text,
            root_cause=root_cause,
            recommended_actions=actions,
            urgency_level=urgency,
            similar_incidents=similar,
            confidence_score=confidence,
            backend_used=backend,
            latency_seconds=round(latency, 3),
            anomaly_fingerprint=fingerprint,
            raw_rag_output=rag_output,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def explain(self, anomaly: dict[str, Any]) -> ExplanationResult:
        """
        Generate a structured anomaly explanation.

        Results are cached in memory using the anomaly fingerprint as the key.
        Subsequent calls with an identical anomaly return immediately from cache.

        Parameters
        ----------
        anomaly : dict containing at minimum:
            - ``sensor_id``       (str): Sensor identifier
            - ``anomaly_type``    (str): 'spike' | 'drift' | 'flatline' | 'oscillation'
            - ``severity``        (str): 'low' | 'medium' | 'high' | 'critical'
            - ``current_value``   (str): Sensor reading with units
            - ``threshold``       (str): Normal operating threshold
            - ``detection_time``  (str): ISO-8601 timestamp
            - ``duration_seconds`` (int): How long the anomaly has been active
            Optional keys:
            - ``description``, ``additional_context``, ``process_context``,
              ``correlated_sensors``, ``unit_description``, ``operator_present``

        Returns
        -------
        ExplanationResult
            Structured explanation with all fields populated.

        Examples
        --------
        >>> explainer = AnomalyExplainer(llm_backend="fallback")
        >>> result = explainer.explain({
        ...     "sensor_id": "TEMP-REACTOR-07",
        ...     "anomaly_type": "spike",
        ...     "severity": "critical",
        ...     "current_value": "412°C",
        ...     "threshold": "320°C",
        ...     "detection_time": "2024-01-15T03:42:17Z",
        ...     "duration_seconds": 120,
        ... })
        >>> print(result.urgency_level)
        IMMEDIATE
        """
        fingerprint = _build_anomaly_fingerprint(anomaly)
        anomaly_json = json.dumps(anomaly, sort_keys=True, ensure_ascii=True)

        try:
            result = self._cached_explain(fingerprint, anomaly_json)
            logger.debug(
                "Explanation generated for sensor=%s (fingerprint=%s, cached=%s, confidence=%.2f)",
                anomaly.get("sensor_id", "?"),
                fingerprint,
                getattr(self._cached_explain, "cache_info", lambda: None)(),
                result.confidence_score,
            )
            return result

        except Exception as exc:
            logger.error(
                "AnomalyExplainer.explain failed for sensor=%s: %s",
                anomaly.get("sensor_id", "?"),
                exc,
                exc_info=True,
            )
            return _build_fallback_result(anomaly, str(exc))

    def explain_batch(self, anomalies: list[dict[str, Any]]) -> list[ExplanationResult]:
        """
        Generate explanations for a list of anomaly events.

        Each event is processed independently; a failure on one does not
        affect the others. Cache hits are fully utilised per event.

        Parameters
        ----------
        anomalies : List of anomaly event dicts (same schema as ``explain``).

        Returns
        -------
        list[ExplanationResult]
            One ExplanationResult per input event, in the same order.
        """
        results: list[ExplanationResult] = []
        total = len(anomalies)
        for i, anomaly in enumerate(anomalies, start=1):
            logger.info(
                "explain_batch: processing %d/%d (sensor=%s)",
                i, total, anomaly.get("sensor_id", "?")
            )
            results.append(self.explain(anomaly))
        return results

    def cache_info(self) -> dict[str, Any]:
        """
        Return LRU cache statistics for the internal explain cache.

        Returns
        -------
        dict with keys: hits, misses, maxsize, currsize.
        """
        info = self._cached_explain.cache_info()
        return {
            "hits":     info.hits,
            "misses":   info.misses,
            "maxsize":  info.maxsize,
            "currsize": info.currsize,
        }

    def clear_cache(self) -> None:
        """Invalidate all cached explanations."""
        self._cached_explain.cache_clear()
        logger.info("AnomalyExplainer cache cleared.")
