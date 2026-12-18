"""Chopstick v1 web demo: talk to the model from a browser.

    pip install "chopstick[web] @ git+https://github.com/GiddyNaya/chopstick"
    chopstick-web                   # or: python -m chopstick.web
    # then open http://127.0.0.1:8000

The browser streams microphone audio to /ws and plays what comes back.

  browser -> server   binary: float32 mono PCM at 16 kHz
                      text:   {"type": "text", "text": "..."} | {"type": "interrupt"} | {"type": "reset"}
                              | {"type": "voice", "name": "Zoey"}
  server -> browser   binary: float32 mono PCM at the model's output rate (reply audio)
                      text:   {"type": "ready" | "speech_start" | "partial" | "user" | "text"
                                       | "interrupted" | "done" | "closed", ...}

Every connection is its own conversation. They all share one loaded model, so
there is no fixed limit: the recognizer and the voice run in parallel, and the
language model writes one reply at a time, so replies that start in the same
instant queue for a fraction of a second.

By default the server listens on localhost only and has no limits; it has no
authentication. For a shared, public deployment, set these in the environment:

    CHOPSTICK_HOST=0.0.0.0        listen on all interfaces
    CHOPSTICK_PORT=7860
    CHOPSTICK_MAX_SESSIONS=4      refuse further conversations beyond this many at once
    CHOPSTICK_SESSION_SECONDS=300 end each conversation after this long
    CHOPSTICK_THREADS=2           CPU threads for the language model and the voice
    CHOPSTICK_NOTICE="..."        a line shown on the page, e.g. about shared hardware
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .. import Chopstick, Event

REPO = Path(__file__).resolve().parent.parent.parent  # the source checkout, when run from one
STATIC = Path(__file__).resolve().parent / "static"

INPUT_RATE = 16_000
HOST = os.environ.get("CHOPSTICK_HOST", "127.0.0.1")
PORT = int(os.environ.get("CHOPSTICK_PORT", "8000"))
MAX_SESSIONS = int(os.environ.get("CHOPSTICK_MAX_SESSIONS", "0"))  # 0 = no limit
SESSION_SECONDS = float(os.environ.get("CHOPSTICK_SESSION_SECONDS", "0"))  # 0 = no limit
THREADS = int(os.environ.get("CHOPSTICK_THREADS", "0"))  # 0 = the model's own setting
NOTICE = os.environ.get("CHOPSTICK_NOTICE", "")
MAX_TEXT = 500  # characters accepted from the typed box
state: dict = {"model": None, "sessions": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading Chopstick v1…", flush=True)
    overrides = {"llm__n_threads": THREADS, "tts__n_threads": THREADS} if THREADS else {}
    state["model"] = await asyncio.to_thread(lambda: Chopstick.from_pretrained(**overrides))
    print("Ready:", {k: round(v, 2) for k, v in state["model"].load_times.items()}, flush=True)
    yield
    state["model"].close()


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
# A page of every voice with a sample clip (made by scripts/make_voice_samples.py).
VOICE_SAMPLES = REPO / "samples" / "voices"
if VOICE_SAMPLES.is_dir():
    app.mount("/voices", StaticFiles(directory=VOICE_SAMPLES, html=True), name="voices")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.websocket("/ws")
async def conversation(ws: WebSocket) -> None:
    await ws.accept()
    if MAX_SESSIONS and state["sessions"] >= MAX_SESSIONS:
        await ws.send_json(
            {"type": "closed", "text": "All demo slots are in use right now. Try again in a minute."}
        )
        await ws.close()
        return
    state["sessions"] += 1
    print(f"conversation opened ({state['sessions']} active)", flush=True)
    model: Chopstick = state["model"]
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue[Event] = asyncio.Queue()
    stream = model.stream(on_event=lambda e: loop.call_soon_threadsafe(outbox.put_nowait, e))

    # Speech recognition runs inside send(), so it gets its own thread.
    mic: queue.Queue[np.ndarray | None] = queue.Queue()

    def listen() -> None:
        while (pcm := mic.get()) is not None:
            stream.send(pcm, INPUT_RATE)

    listener = threading.Thread(target=listen, name="web-mic", daemon=True)
    listener.start()

    async def deliver() -> None:
        while True:
            event = await outbox.get()
            if event.kind == "audio":
                await ws.send_bytes(event.audio.astype("<f4").tobytes())
            else:
                await ws.send_json({"type": event.kind, "text": event.text, **event.data})

    sender = asyncio.create_task(deliver())
    try:
        await ws.send_json(
            {
                "type": "ready",
                "input_sample_rate": INPUT_RATE,
                "output_sample_rate": model.output_sample_rate,
                "voices": model.voice_info(),
                "notice": NOTICE,
                "voices_page": VOICE_SAMPLES.is_dir(),
            }
        )
        started = loop.time()
        while True:
            if SESSION_SECONDS:
                left = SESSION_SECONDS - (loop.time() - started)
                try:
                    message = await asyncio.wait_for(ws.receive(), timeout=max(left, 0.01))
                except asyncio.TimeoutError:
                    limit = (
                        f"{round(SESSION_SECONDS / 60)} minutes"
                        if SESSION_SECONDS >= 120
                        else f"{round(SESSION_SECONDS)} seconds"
                    )
                    await ws.send_json(
                        {
                            "type": "closed",
                            "text": f"This shared demo ends each conversation after {limit}. "
                            "Reload the page to start another.",
                        }
                    )
                    break
            else:
                message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                mic.put(np.frombuffer(message["bytes"], dtype="<f4"))
            elif message.get("text"):
                command = json.loads(message["text"])
                if command.get("type") == "text" and command.get("text", "").strip():
                    stream.send_text(command["text"].strip()[:MAX_TEXT])
                elif command.get("type") == "interrupt":
                    stream.interrupt()
                elif command.get("type") == "reset":
                    stream.reset()
                elif command.get("type") == "voice":
                    name = command.get("name") or None
                    if name is None or name in model.voices:
                        stream.voice = name
    except (WebSocketDisconnect, RuntimeError):
        pass  # the tab went away
    finally:
        sender.cancel()
        mic.put(None)
        await asyncio.to_thread(listener.join)
        await asyncio.to_thread(stream.close)
        state["sessions"] -= 1
        print(f"conversation closed ({state['sessions']} active)", flush=True)


def main() -> None:
    print(f"Chopstick v1 web demo: http://{'127.0.0.1' if HOST == '0.0.0.0' else HOST}:{PORT}", flush=True)
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
