"""Chopstick v1 web demo: talk to the model from a browser.

    pip install -r web/requirements.txt
    python web/server.py            # then open http://127.0.0.1:8000

The browser streams microphone audio to /ws and plays what comes back.

  browser -> server   binary: float32 mono PCM at 16 kHz
                      text:   {"type": "text", "text": "..."} | {"type": "interrupt"} | {"type": "reset"}
                              | {"type": "voice", "name": "Zoey"}
  server -> browser   binary: float32 mono PCM at the model's output rate (reply audio)
                      text:   {"type": "ready" | "speech_start" | "partial" | "user" | "text"
                                       | "interrupted" | "done", ...}

Every connection is its own conversation. They all share one loaded model, so
there is no fixed limit: the recognizer and the voice run in parallel, and the
language model writes one reply at a time, so replies that start in the same
instant queue for a fraction of a second. The server listens on localhost only;
it has no authentication.
"""

from __future__ import annotations

import asyncio
import json
import queue
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

REPO = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(REPO))

from chopstick import Event, Chopstick  # noqa: E402

INPUT_RATE = 16_000
state: dict = {"model": None, "sessions": 0}


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading Chopstick v1…", flush=True)
    state["model"] = await asyncio.to_thread(Chopstick.from_pretrained)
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
            }
        )
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("bytes") is not None:
                mic.put(np.frombuffer(message["bytes"], dtype="<f4"))
            elif message.get("text"):
                command = json.loads(message["text"])
                if command.get("type") == "text" and command.get("text", "").strip():
                    stream.send_text(command["text"].strip())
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


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
