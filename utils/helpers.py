from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, List, Sequence, TypeVar


LOGGER = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class RetryConfig:
    attempts: int = 3
    initial_delay_seconds: float = 1.0
    backoff_multiplier: float = 2.0


def retry_call(func: Callable[[], T], config: RetryConfig | None = None) -> T:
    cfg = config or RetryConfig()
    last_exc: Exception | None = None

    for attempt in range(1, cfg.attempts + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == cfg.attempts:
                break
            delay = cfg.initial_delay_seconds * (cfg.backoff_multiplier ** (attempt - 1))
            LOGGER.debug("Retrying after error: %s (attempt %d/%d)", exc, attempt, cfg.attempts)
            time.sleep(delay)

    raise RuntimeError("Operation failed after retries") from last_exc


def safe_json_loads(payload: str, default: Any) -> Any:
    if not payload or not payload.strip():
        return default

    text = payload.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*", "", text)
        text = text.rstrip("`").strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return default


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 120) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    chunks: List[str] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end])
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def dedupe_keep_order(items: Sequence[str]) -> List[str]:
    seen: set[str] = set()
    output: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            output.append(item)
    return output


def flatten(list_of_lists: Iterable[Iterable[T]]) -> List[T]:
    out: List[T] = []
    for block in list_of_lists:
        out.extend(block)
    return out
