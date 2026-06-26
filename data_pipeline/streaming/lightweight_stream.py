"""
lightweight_stream.py
=====================
Lightweight in-memory streaming to replace Kafka and Apache Flink.

Features:
  - Thread-safe message queues per topic
  - Configurable retention and max size
  - Consumer groups with offsets
  - No external dependencies (no Kafka, no Flink)
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)


@dataclass
class StreamMessage:
    """A single message in the stream."""
    topic: str
    key: str
    value: str
    timestamp: float = field(default_factory=time.time)
    offset: int = 0


class LightweightStream:
    """
    In-memory streaming system to replace Kafka/Flink.
    
    Thread-safe message queues with consumer group support.
    """
    
    def __init__(self, max_messages_per_topic: int = 10000):
        self._topics: dict[str, deque[StreamMessage]] = defaultdict(
            lambda: deque(maxlen=max_messages_per_topic)
        )
        self._lock = threading.Lock()
        self._consumers: dict[str, dict[str, int]] = defaultdict(dict)
        self._offsets: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        
        logger.info("LightweightStream initialized (max_messages=%d)", max_messages_per_topic)
    
    def publish(self, topic: str, key: str, value: str | dict) -> None:
        """
        Publish a message to a topic.
        
        Parameters
        ----------
        topic : str
            Topic name.
        key : str
            Message key for partitioning.
        value : str | dict
            Message value (dict will be JSON-serialized).
        """
        if isinstance(value, dict):
            value = json.dumps(value, separators=(",", ":"))
        
        with self._lock:
            offset = len(self._topics[topic])
            msg = StreamMessage(
                topic=topic,
                key=key,
                value=value,
                offset=offset,
            )
            self._topics[topic].append(msg)
    
    def consume(
        self,
        topic: str,
        consumer_id: str = "default",
        limit: int = 100,
        timeout_ms: int = 100,
    ) -> list[StreamMessage]:
        """
        Consume messages from a topic.
        
        Parameters
        ----------
        topic : str
            Topic name.
        consumer_id : str
            Consumer identifier for offset tracking.
        limit : int
            Maximum messages to return.
        timeout_ms : int
            Timeout in milliseconds (for polling).
            
        Returns
        -------
        list[StreamMessage]
            List of consumed messages.
        """
        with self._lock:
            current_offset = self._offsets[topic][consumer_id]
            messages = list(self._topics[topic])
            
            # Get messages from current offset
            new_messages = messages[current_offset:current_offset + limit]
            
            # Update offset
            if new_messages:
                self._offsets[topic][consumer_id] = current_offset + len(new_messages)
            
            return new_messages
    
    def peek(
        self,
        topic: str,
        limit: int = 10,
    ) -> list[StreamMessage]:
        """
        Peek at recent messages without consuming.
        
        Parameters
        ----------
        topic : str
            Topic name.
        limit : int
            Number of recent messages to return.
            
        Returns
        -------
        list[StreamMessage]
            Recent messages.
        """
        with self._lock:
            messages = list(self._topics[topic])
            return messages[-limit:]
    
    def get_offset(self, topic: str, consumer_id: str = "default") -> int:
        """Get current offset for a consumer."""
        return self._offsets[topic][consumer_id]
    
    def get_topics(self) -> list[str]:
        """List all topics."""
        return list(self._topics.keys())
    
    def get_message_count(self, topic: str) -> int:
        """Get number of messages in a topic."""
        return len(self._topics[topic])
    
    def clear(self, topic: str | None = None) -> None:
        """Clear messages from a topic or all topics."""
        with self._lock:
            if topic:
                self._topics[topic].clear()
                self._offsets[topic].clear()
            else:
                self._topics.clear()
                self._offsets.clear()


class StreamProducer:
    """
    Stream producer for publishing sensor data.
    Replaces Kafka producer.
    """
    
    def __init__(self, stream: LightweightStream):
        self._stream = stream
        self._stats = {"sent": 0, "errors": 0}
    
    def send(self, topic: str, key: str, value: str | dict) -> None:
        """Send a message to a topic."""
        try:
            self._stream.publish(topic, key, value)
            self._stats["sent"] += 1
        except Exception as e:
            logger.error("Send error: %s", e)
            self._stats["errors"] += 1
    
    @property
    def stats(self) -> dict[str, int]:
        return dict(self._stats)


class StreamConsumer:
    """
    Stream consumer for processing sensor data.
    Replaces Kafka consumer + Flink processing.
    """
    
    def __init__(
        self,
        stream: LightweightStream,
        topic: str,
        consumer_id: str,
        processor: Callable[[StreamMessage], None],
        batch_size: int = 100,
        poll_interval_ms: int = 100,
    ):
        self._stream = stream
        self._topic = topic
        self._consumer_id = consumer_id
        self._processor = processor
        self._batch_size = batch_size
        self._poll_interval_ms = poll_interval_ms
        self._running = False
        self._thread: threading.Thread | None = None
    
    def start(self) -> None:
        """Start consuming messages in background thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._consume_loop,
            name=f"consumer-{self._consumer_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info("Consumer %s started on topic %s", self._consumer_id, self._topic)
    
    def stop(self) -> None:
        """Stop consuming messages."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5.0)
        logger.info("Consumer %s stopped", self._consumer_id)
    
    def _consume_loop(self) -> None:
        """Main consumption loop."""
        while self._running:
            messages = self._stream.consume(
                self._topic,
                self._consumer_id,
                limit=self._batch_size,
            )
            
            for msg in messages:
                try:
                    self._processor(msg)
                except Exception as e:
                    logger.error("Processing error: %s", e)
            
            time.sleep(self._poll_interval_ms / 1000.0)


# Global stream instance
_stream: LightweightStream | None = None


def get_stream() -> LightweightStream:
    """Get or create the global stream instance."""
    global _stream
    if _stream is None:
        _stream = LightweightStream()
    return _stream
