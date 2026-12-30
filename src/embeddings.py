from collections import deque
import re
import time
from typing import Sequence

import numpy as np
from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.config import get_settings


def l2_normalize(vector: Sequence[float]) -> np.ndarray:
    """L2-normalize a truncated 768-dim embedding into a float32 NumPy array."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm > 0.0:
        arr = arr / norm
    return arr


def _estimate_batch_tokens(texts: Sequence[str]) -> int:
    """Conservative token estimate (~3 chars/token) to stay safely under TPM caps."""
    return sum(max(1, len(t) // 3) for t in texts)


def _extract_retry_seconds(error_text: str) -> float | None:
    """Parse server-suggested retry delay if present in a 429 message."""
    match = re.search(r"retry(?:\s+in|Delay['\":\s]+)(\d+(?:\.\d+)?)s", error_text, re.IGNORECASE)
    return float(match.group(1)) if match else None


class GeminiEmbedder:
    """Batched wrapper around google-genai for gemini-embedding-001 (768-dim)."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        output_dim: int | None = None,
        max_tpm: int = 24_000,
    ) -> None:
        settings = get_settings()
        key = api_key or settings.gemini_api_key
        if not key or key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not set. Add your key to .env before running ingestion."
            )

        self.client = genai.Client(api_key=key)
        self.model = model or settings.embedding_model
        self.output_dim = output_dim or settings.embedding_dim
        self.max_tpm = max_tpm
        self._token_window: deque[tuple[float, int]] = deque()

    def _wait_for_tpm_budget(self, needed_tokens: int) -> None:
        if self.max_tpm <= 0:
            return

        window_sec = 62.0
        while True:
            now = time.monotonic()
            while self._token_window and (now - self._token_window[0][0]) >= window_sec:
                self._token_window.popleft()

            used = sum(tok for _, tok in self._token_window)
            if not self._token_window or (used + needed_tokens) <= self.max_tpm:
                return

            oldest_ts = self._token_window[0][0]
            sleep_sec = max(1.0, window_sec - (now - oldest_ts) + 0.5)
            print(
                f"  [PACE] {used:,}/{self.max_tpm:,} est. TPM used; "
                f"sleeping {sleep_sec:.1f}s for window reset..."
            )
            time.sleep(sleep_sec)

    def _embed_batch_with_retry(
        self,
        texts: list[str],
        task_type: str,
        max_retries: int = 6,
    ) -> list[np.ndarray]:
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.output_dim,
        )
        est_tokens = _estimate_batch_tokens(texts)

        for attempt in range(max_retries):
            self._wait_for_tpm_budget(est_tokens)
            try:
                response = self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=config,
                )
                if not response.embeddings or len(response.embeddings) != len(texts):
                    raise RuntimeError(
                        f"Expected {len(texts)} embeddings, got "
                        f"{0 if not response.embeddings else len(response.embeddings)}"
                    )
                self._token_window.append((time.monotonic(), est_tokens))
                return [l2_normalize(emb.values) for emb in response.embeddings]
            except APIError as exc:
                status = getattr(exc, "code", None)
                is_retryable = status in {429, 500, 502, 503, 504}
                if not is_retryable or attempt == max_retries - 1:
                    raise

                suggested = _extract_retry_seconds(str(exc)) if status == 429 else None
                if suggested is not None:
                    sleep_sec = suggested + 2.0
                elif status == 429:
                    sleep_sec = min(25.0 * (attempt + 1), 65.0)
                else:
                    sleep_sec = min(2.0 ** attempt * 1.5, 30.0)

                suggested = _extract_retry_seconds(str(exc)) if status == 429 else None
                if suggested is not None and suggested > 120.0:
                    raise RuntimeError(
                        f"Daily Gemini embedding quota exhausted (resets in {suggested / 3600:.1f}h). "
                        "Previously completed PDFs are safely saved in Postgres; rerun after reset."
                    ) from exc    

                print(
                    f"  [WARN] Gemini API error ({status}); retrying in {sleep_sec:.1f}s "
                    f"(attempt {attempt + 1}/{max_retries})..."
                )
                time.sleep(sleep_sec)

        raise RuntimeError("Unreachable retry loop exit")

    def embed_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 20,
        inter_batch_delay: float = 0.2,
    ) -> list[np.ndarray]:
        """Embed document chunks using RETRIEVAL_DOCUMENT task type."""
        if not texts:
            return []

        vectors: list[np.ndarray] = []
        text_list = list(texts)
        for start in range(0, len(text_list), batch_size):
            batch = text_list[start : start + batch_size]
            vectors.extend(self._embed_batch_with_retry(batch, task_type="RETRIEVAL_DOCUMENT"))
            if inter_batch_delay > 0 and start + batch_size < len(text_list):
                time.sleep(inter_batch_delay)
        return vectors

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single search query using RETRIEVAL_QUERY task type."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty")
        return self._embed_batch_with_retry([cleaned], task_type="RETRIEVAL_QUERY")[0]