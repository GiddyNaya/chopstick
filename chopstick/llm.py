"""Reasoning with LFM2.5 1.2B Instruct (Q4_K_M GGUF) on llama.cpp."""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Iterator

from .config import ABOUT_QUESTION, LlmConfig

# Snapshots kept for a model whose memory cannot drop the end of what it holds: the first one
# (the prompt every conversation starts with) and the latest few.
MAX_SNAPSHOTS = 4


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
        # LFM2 and other hybrid models cannot drop the end of what is in their memory, only all
        # of it, so a turn that does not simply continue the last one (a new conversation, a
        # reply that was cut short) would be read again from the top. For those the memory is
        # put back from a snapshot instead. Found out in warm_up.
        self._no_partial_removal = False
        self._snapshots: list[tuple[list[int], bytes]] = []  # (tokens, memory), shortest first
        self._formatter = None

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
        import llama_cpp

        llm = self._llm
        # Find out with two tokens whether this memory can drop the end of a sequence.
        llm.eval(llm.tokenize(b"Hello there", add_bos=True)[:2])
        partial = llm._ctx.kv_cache_seq_rm(-1, 1, -1)
        llm.reset()
        llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(llm._ctx.ctx), True)
        self._no_partial_removal = not partial and self._set_formatter()
        if self._no_partial_removal:
            # What a conversation that opens with the user and one that opens with a greeting
            # share is what every conversation starts with: the system prompt. It is read once
            # and a snapshot of it kept, for each new conversation to start from.
            hello = self._tokens(self.messages([], "Hello"))
            other = self._tokens(self.messages([{"role": "assistant", "content": "Hi."}], "Hello"))
            shared = 0
            while shared < min(len(hello), len(other)) and hello[shared] == other[shared]:
                shared += 1
            llm.eval(hello[:shared])
            self._take_snapshot(hello[:shared])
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

    # ------------------------------------------------------------ snapshots

    def _set_formatter(self) -> bool:
        """The model's own chat template, to know a prompt's tokens before it is run."""
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter

        llm = self._llm
        template = llm.metadata.get("tokenizer.chat_template")
        if not template or llm.chat_format != "chat_template.default":
            return False
        text = llm._model.token_get_text
        self._formatter = Jinja2ChatFormatter(
            template=template,
            eos_token=text(llm.token_eos()),
            bos_token=text(llm.token_bos()),
            stop_token_ids=[llm.token_eos()],
        )
        return True

    def _tokens(self, messages: list[dict]) -> list[int]:
        prompt = self._formatter(messages=messages)
        return self._llm.tokenize(prompt.prompt.encode("utf-8"), add_bos=not prompt.added_special, special=True)

    def _take_snapshot(self, tokens: list[int]) -> None:
        """Remember the memory as it is now, i.e. after `tokens`."""
        import ctypes

        import llama_cpp

        if not tokens or any(kept == tokens for kept, _ in self._snapshots):
            return
        ctx = self._llm._ctx.ctx
        size = llama_cpp.llama_state_seq_get_size(ctx, 0)
        buffer = (ctypes.c_uint8 * size)()
        written = llama_cpp.llama_state_seq_get_data(ctx, buffer, size, 0)
        if not written:
            return
        self._snapshots.append((list(tokens), bytes(buffer)[:written]))
        self._snapshots.sort(key=lambda snapshot: len(snapshot[0]))
        # When there are too many, the second shortest goes: the shortest is where every
        # conversation starts, the longest ones belong to the current one.
        if len(self._snapshots) > MAX_SNAPSHOTS:
            del self._snapshots[1]

    def _restore_snapshot(self, head: list[int]) -> int:
        """Put the memory back to the longest snapshot `head` starts with. Returns how many
        tokens are then in the memory; 0 when none fits and the memory is empty."""
        import ctypes

        import llama_cpp

        llm = self._llm
        ctx = llm._ctx.ctx
        llm.reset()
        llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(ctx), True)
        for tokens, state in reversed(self._snapshots):
            n = len(tokens)
            if n > len(head) or head[:n] != tokens:
                continue
            buffer = (ctypes.c_uint8 * len(state)).from_buffer_copy(state)
            if not llama_cpp.llama_state_seq_set_data(ctx, buffer, len(state), 0):
                llama_cpp.llama_memory_clear(llama_cpp.llama_get_memory(ctx), True)
                continue
            llm.input_ids[:n] = tokens
            llm.n_tokens = n
            return n
        return 0

    def _prepare(self, messages: list[dict]) -> None:
        """Bring the memory to just before the reply to `messages`, by way of a snapshot when
        the prompt does not continue what is there, and keep a snapshot of that point: where
        the next prompt branches off if this reply is cut short."""
        llm = self._llm
        tokens = self._tokens(messages)
        head = tokens[:-1]  # the last token is left for the generation to read
        if len(tokens) + 8 >= llm.n_ctx():
            return  # too long: left to the generation to refuse
        cached = llm._input_ids.tolist()
        common = 0
        for a, b in zip(cached, head):
            if a != b:
                break
            common += 1
        kept, branch = len(cached), 0
        if common < len(cached):
            kept = self._restore_snapshot(head)
            branch = common if common > kept else 0
        if branch:
            # Where this prompt leaves the last one, a later one is likely to as well.
            llm.eval(head[kept:branch])
            self._take_snapshot(head[:branch])
            kept = branch
        if kept < len(head):
            llm.eval(head[kept:])
        self._take_snapshot(head)

    # ----------------------------------------------------------- generation

    def _generate(
        self, messages: list[dict], cancel: threading.Event | None, max_tokens: int | None
    ) -> Iterator[str]:
        if self._no_partial_removal:
            self._prepare(messages)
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
