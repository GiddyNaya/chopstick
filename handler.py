"""Hugging Face Inference Endpoints entry point: speech in, speech out.

Request body: the bytes of a 16-bit WAV file (Content-Type: audio/wav), or JSON

    {"inputs": "<base64 WAV>", "parameters": {"history": [...], "voice": "Zoey"}}

Response:

    {"audio": "<base64 WAV>", "sample_rate": 24000, "text": "...",
     "user_text": "...", "history": [...], "timings_ms": {...}}

Send `history` back with the next request to continue the conversation.
"""

from __future__ import annotations

import base64
from typing import Any

from chopstick import Chopstick, read_wav, wav_bytes


class EndpointHandler:
    def __init__(self, path: str = ".") -> None:
        self.model = Chopstick.from_pretrained(path)

    def __call__(self, data: dict[str, Any]) -> dict[str, Any]:
        inputs = data.get("inputs", data)
        if isinstance(inputs, str):
            inputs = base64.b64decode(inputs)
        if not isinstance(inputs, (bytes, bytearray)):
            raise ValueError("inputs must be WAV bytes or a base64-encoded WAV string")
        audio, sample_rate = read_wav(bytes(inputs))

        parameters = data.get("parameters") or {}
        out = self.model.generate(
            audio, sample_rate, history=parameters.get("history"), voice=parameters.get("voice")
        )
        return {
            "audio": base64.b64encode(wav_bytes(out.audio, out.sample_rate)).decode(),
            "sample_rate": out.sample_rate,
            "text": out.text,
            "user_text": out.user_text,
            "history": out.history,
            "timings_ms": out.timings_ms,
        }
