"""Reasoning with Llama 3.2 1B Instruct (Q4_K_M GGUF) on llama.cpp."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Iterator

from .config import ABOUT_QUESTION, LlmConfig


class Reasoner:
    def __init__(self, cfg: LlmConfig, model_dir: Path) -> None:
        from llama_cpp import Llama

        path = model_dir / cfg.path
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing. Run: python scripts/build_model.py")
        self.cfg = cfg
        self.context_tokens = 0  # tokens in the context window after the last reply
        # llama.cpp runs one generation at a time per context. Replies take a
        # fraction of a second to write, so concurrent conversations queue here.
        self._busy = threading.Lock()
        self._llm = Llama(
            model_path=str(path),
            n_ctx=cfg.n_ctx,
            n_threads=cfg.n_threads,
            n_threads_batch=cfg.n_threads,
            n_gpu_layers=cfg.n_gpu_layers,
            verbose=False,
        )

    def messages(self, history: list[dict], user_text: str) -> list[dict]:
        keep = self.cfg.max_history_turns * 2
        system = self.cfg.system_prompt
        # Asked about itself, the model is handed the facts for this turn only. They go at
        # the end of the system prompt, so the cached prompt before them is still reused.
        if self.cfg.about and re.search(ABOUT_QUESTION, user_text, re.IGNORECASE):
            system = f"{system} Facts about you, for this answer: {self.cfg.about}"
        return [
            {"role": "system", "content": system},
            *history[-keep:],
            {"role": "user", "content": user_text},
        ]

    def warm_up(self) -> None:
        """Evaluate the system prompt once so the first real turn reuses its KV cache."""
        for _ in self.stream(self.messages([], "Hello"), max_tokens=1):
            pass

    def stream(
        self,
        messages: list[dict],
        cancel: threading.Event | None = None,
        max_tokens: int | None = None,
    ) -> Iterator[str]:
        """Yield text deltas. llama.cpp reuses the KV cache for the shared prefix,
        so in a single conversation each turn only evaluates the new message."""
        while not self._busy.acquire(timeout=0.05):
            if cancel is not None and cancel.is_set():
                return  # gave up waiting for another conversation's reply
        try:
            yield from self._generate(messages, cancel, max_tokens)
            # How full the context window is after this reply: prompt plus reply.
            self.context_tokens = self._llm.n_tokens
        finally:
            self._busy.release()

    def _generate(
        self, messages: list[dict], cancel: threading.Event | None, max_tokens: int | None
    ) -> Iterator[str]:
        stream = self._llm.create_chat_completion(
            messages=messages,
            stream=True,
            max_tokens=max_tokens or self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            top_p=self.cfg.top_p,
            repeat_penalty=self.cfg.repeat_penalty,
        )
        try:
            for part in stream:
                if cancel is not None and cancel.is_set():
                    break
                delta = part["choices"][0]["delta"].get("content")
                if delta:
                    yield delta
        finally:
            stream.close()
