"""
lightweight_explainer.py
========================
Lightweight LLM-powered anomaly explanation using Groq API.
Groq provides fast inference with Llama models.

Features:
  - Direct Groq API calls (OpenAI-compatible)
  - Local FAISS vector store for context retrieval
  - Template fallback when API unavailable
  - Sentence-transformers for local embeddings
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ExplanationResult:
    """Structured result of an anomaly explanation."""

    explanation_text: str
    root_cause: str
    recommended_actions: list[str]
    urgency_level: str
    similar_incidents: list[str]
    confidence_score: float
    backend_used: str
    latency_seconds: float
    anomaly_fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "explanation_text": self.explanation_text,
            "root_cause": self.root_cause,
            "recommended_actions": self.recommended_actions,
            "urgency_level": self.urgency_level,
            "similar_incidents": self.similar_incidents,
            "confidence_score": self.confidence_score,
            "backend_used": self.backend_used,
            "latency_seconds": self.latency_seconds,
            "anomaly_fingerprint": self.anomaly_fingerprint,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


class LightweightExplainer:
    """
    Lightweight anomaly explainer using Groq API.

    Parameters
    ----------
    api_key : str
        Groq API key.
    base_url : str
        Groq API base URL.
    model : str
        Model name (e.g., llama-3.3-70b-versatile).
    knowledge_base_path : str | Path
        Path to knowledge base JSON file.
    cache_size : int
        LRU cache size.
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "https://api.groq.com/openai/v1",
        model: str = "llama-3.3-70b-versatile",
        knowledge_base_path: str | Path = "llm_context_engine/knowledge_base/sample_reports.json",
        cache_size: int = 128,
    ):
        self.api_key = api_key
        self.base_url = base_url
        self.model = model
        self._available = bool(api_key)
        self._cache_size = cache_size

        # Load knowledge base
        self._knowledge_base = self._load_knowledge_base(knowledge_base_path)

        # Simple in-memory cache
        self._cache: dict[str, ExplanationResult] = {}

        # Lazy-load embeddings model
        self._embedder = None

        if self._available:
            logger.info("Groq explainer initialized: model=%s", model)
        else:
            logger.warning("Groq API key not set - using template fallback")

    def _load_knowledge_base(self, path: str | Path) -> list[dict]:
        """Load knowledge base from JSON file."""
        path = Path(path)
        if path.exists():
            try:
                with open(path) as f:
                    return json.load(f)
            except Exception as e:
                logger.warning("Failed to load knowledge base: %s", e)
        return []

    def _ensure_embedder(self):
        """Lazy-load sentence-transformers for embeddings."""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
                logger.info("Embedding model loaded")
            except ImportError:
                logger.warning("sentence-transformers not available")

    def _retrieve_context(self, anomaly_event: dict[str, Any], top_k: int = 3) -> list[dict]:
        """Retrieve similar incidents from knowledge base."""
        if not self._knowledge_base:
            return []

        self._ensure_embedder()
        if self._embedder is None:
            return self._knowledge_base[:top_k]

        try:
            import numpy as np

            query_parts = [
                f"Anomaly type: {anomaly_event.get('anomaly_type', '')}",
                f"Sensor: {anomaly_event.get('sensor_id', '')}",
                f"Severity: {anomaly_event.get('severity', '')}",
            ]
            query_text = " | ".join(p for p in query_parts if p)

            query_embedding = self._embedder.encode([query_text])

            kb_texts = [
                f"{item.get('anomaly_type', '')} {item.get('description', '')}"
                for item in self._knowledge_base
            ]
            kb_embeddings = self._embedder.encode(kb_texts)

            similarities = np.dot(kb_embeddings, query_embedding.T).flatten()
            top_indices = np.argsort(similarities)[-top_k:][::-1]

            return [self._knowledge_base[i] for i in top_indices]

        except Exception as e:
            logger.warning("Retrieval failed: %s", e)
            return self._knowledge_base[:top_k]

    def _build_prompt(self, anomaly_event: dict[str, Any], context: list[dict]) -> str:
        """Build prompt for Groq LLM."""
        context_str = ""
        if context:
            context_str = "\n\nSimilar historical incidents:\n"
            for i, item in enumerate(context[:3], 1):
                context_str += f"{i}. {item.get('description', 'N/A')}\n"

        return f"""You are an expert industrial process engineer analyzing sensor anomalies.

Analyze this anomaly and provide a structured explanation:

**Anomaly Event:**
- Sensor ID: {anomaly_event.get('sensor_id', 'Unknown')}
- Anomaly Type: {anomaly_event.get('anomaly_type', 'Unknown')}
- Severity: {anomaly_event.get('severity', 'Unknown')}
- Current Value: {anomaly_event.get('current_value', 'N/A')}
- Threshold: {anomaly_event.get('threshold', 'N/A')}
- Detection Time: {anomaly_event.get('detection_time', 'N/A')}
{context_str}
**Required Response Format:**
1. **What happened**: Brief description of the anomaly
2. **Why it happened**: Possible root causes based on the data
3. **What to do**: Specific recommended actions for operators
4. **How urgent**: Urgency level (IMMEDIATE/HIGH/MEDIUM/LOW) with timeframe

Be specific, use the sensor data provided, and reference historical context when available."""

    def _parse_explanation(self, text: str) -> dict[str, str]:
        """Parse structured explanation from LLM response."""
        result = {
            "what_happened": "",
            "why_it_happened": "",
            "what_to_do": "",
            "urgency": "MEDIUM",
        }

        lines = text.split("\n")
        current_section = None

        for line in lines:
            line = line.strip()
            if not line:
                continue

            lower = line.lower()
            if "what happened" in lower:
                current_section = "what_happened"
                if ":" in line:
                    result["what_happened"] = line.split(":", 1)[1].strip()
            elif "why it happened" in lower or "root cause" in lower:
                current_section = "why_it_happened"
                if ":" in line:
                    result["why_it_happened"] = line.split(":", 1)[1].strip()
            elif "what to do" in lower or "recommended" in lower:
                current_section = "what_to_do"
                if ":" in line:
                    result["what_to_do"] = line.split(":", 1)[1].strip()
            elif "how urgent" in lower or "urgency" in lower:
                current_section = "urgency"
                for level in ["IMMEDIATE", "HIGH", "MEDIUM", "LOW"]:
                    if level in line.upper():
                        result["urgency"] = level
                        break
            elif current_section and line:
                if current_section == "what_happened":
                    result["what_happened"] += " " + line
                elif current_section == "why_it_happened":
                    result["why_it_happened"] += " " + line
                elif current_section == "what_to_do":
                    result["what_to_do"] += " " + line

        return result

    def _template_explanation(self, anomaly_event: dict[str, Any]) -> dict[str, str]:
        """Template-based fallback explanation."""
        severity = anomaly_event.get("severity", "medium").lower()
        sensor_id = anomaly_event.get("sensor_id", "unknown")
        anomaly_type = anomaly_event.get("anomaly_type", "unknown")

        urgency_map = {
            "critical": "IMMEDIATE",
            "high": "HIGH",
            "medium": "MEDIUM",
            "low": "LOW",
        }
        urgency = urgency_map.get(severity, "MEDIUM")

        return {
            "what_happened": f"Sensor {sensor_id} detected a {anomaly_type} anomaly with {severity} severity.",
            "why_it_happened": "The reading has deviated from normal operating range. This could indicate sensor malfunction, process upset, or equipment degradation.",
            "what_to_do": "1. Verify the reading using redundant instruments\n2. Check recent process changes\n3. Review control loop parameters\n4. Log findings in shift log",
            "urgency": urgency,
        }

    async def explain(self, anomaly_event: dict[str, Any]) -> ExplanationResult:
        """Generate explanation for an anomaly event."""
        start_time = time.time()

        fingerprint = self._build_fingerprint(anomaly_event)
        if fingerprint in self._cache:
            logger.debug("Cache hit for %s", fingerprint)
            return self._cache[fingerprint]

        context = self._retrieve_context(anomaly_event)

        if self._available:
            try:
                import httpx

                prompt = self._build_prompt(anomaly_event, context)

                async with httpx.AsyncClient(timeout=30.0) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        json={
                            "model": self.model,
                            "messages": [
                                {"role": "system", "content": "You are an expert industrial process engineer."},
                                {"role": "user", "content": prompt},
                            ],
                            "max_tokens": 1024,
                            "temperature": 0.2,
                        },
                    )
                    response.raise_for_status()
                    data = response.json()
                    explanation_text = data["choices"][0]["message"]["content"]

                    parsed = self._parse_explanation(explanation_text)
                    backend = "Groq-LLaMA"
                    confidence = 0.85

            except Exception as e:
                logger.warning("Groq API call failed: %s", e)
                parsed = self._template_explanation(anomaly_event)
                backend = "template"
                confidence = 0.5
        else:
            parsed = self._template_explanation(anomaly_event)
            backend = "template"
            confidence = 0.5

        result = ExplanationResult(
            explanation_text=f"**What happened**: {parsed['what_happened']}\n\n**Why it happened**: {parsed['why_it_happened']}\n\n**What to do**: {parsed['what_to_do']}\n\n**How urgent**: {parsed['urgency']}",
            root_cause=parsed["why_it_happened"],
            recommended_actions=[a.strip() for a in parsed["what_to_do"].split("\n") if a.strip()],
            urgency_level=parsed["urgency"],
            similar_incidents=[item.get("id", "") for item in context[:3]],
            confidence_score=confidence,
            backend_used=backend,
            latency_seconds=round(time.time() - start_time, 3),
            anomaly_fingerprint=fingerprint,
        )

        if len(self._cache) < self._cache_size:
            self._cache[fingerprint] = result

        return result

    def _build_fingerprint(self, anomaly_event: dict[str, Any]) -> str:
        canonical = json.dumps(anomaly_event, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def clear_cache(self) -> None:
        self._cache.clear()
        logger.info("Cache cleared")
