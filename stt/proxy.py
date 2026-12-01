"""Wyoming STT proxy: Google Cloud STT within the free tier, Gemini as fallback.

Google Cloud Speech-to-Text V1 bills each request rounded up to 15 s and gives
60 free minutes per month. This proxy reserves budget *before* every Google
request (worst case = MAX_GOOGLE_AUDIO_S), caps the audio it sends to Google at
that length, and books the real billed time afterwards. When the monthly limit
would be exceeded, it transcribes with Gemini (free tier API key) instead.
"""

import argparse
import asyncio
import io
import json
import logging
import math
import os
import struct
import time
import wave
from collections import deque
from datetime import datetime
from functools import partial
from pathlib import Path
from zoneinfo import ZoneInfo

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioChunkConverter, AudioStart, AudioStop
from wyoming.event import Event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info
from wyoming.server import AsyncEventHandler, AsyncServer

_LOGGER = logging.getLogger("stt-proxy")

RATE, WIDTH, CHANNELS = 16000, 2, 1
BILLING_TZ = ZoneInfo("America/Los_Angeles")  # Google bills per calendar month, Pacific time


def env(name: str, default: str) -> str:
    return os.environ.get(name, default)


GOOGLE_KEY_FILE = Path(env("GOOGLE_KEY_FILE", "/secrets/google-sa.json"))
GOOGLE_MODEL = env("GOOGLE_MODEL", "latest_short")
GOOGLE_LIMIT_S = int(env("GOOGLE_MONTHLY_LIMIT_SECONDS", str(58 * 60)))
MAX_GOOGLE_AUDIO_S = int(env("MAX_GOOGLE_AUDIO_SECONDS", "30"))
GEMINI_API_KEY = env("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = env("GEMINI_MODEL", "gemini-3.1-flash-lite")
LANGUAGE = env("LANGUAGE", "de-DE")
STATE_FILE = Path(env("STATE_FILE", "/data/usage.json"))
# Voice activity detection: nothing is sent anywhere until speech is heard.
VAD_MODE = int(env("VAD_MODE", "2"))  # 0 = lenient ... 3 = strict
VAD_FRAME_BYTES = RATE * WIDTH * CHANNELS * 30 // 1000  # 30 ms frames
VAD_WINDOW_FRAMES = 10  # look at the last 300 ms ...
VAD_MIN_SPEECH_FRAMES = int(env("VAD_MIN_SPEECH_FRAMES", "5"))  # ... need >= 150 ms speech
VAD_PREROLL_BYTES = RATE * WIDTH * CHANNELS * 1  # 1 s of audio before detection
# Frames quieter than this never count as speech. Measured on the phone:
# silence/room noise peaked at 232, quiet speech stayed fully detected at 400.
VAD_MIN_RMS = int(env("VAD_MIN_RMS", "350"))
# Diagnostics: keep the last recordings locally (never sent anywhere) and log VAD stats.
DEBUG_AUDIO = env("DEBUG_AUDIO", "0") == "1"
DEBUG_DIR = STATE_FILE.parent / "debug"
DEBUG_KEEP = 10
GEMINI_PROMPT = env(
    "GEMINI_PROMPT",
    "Transkribiere diese Sprachaufnahme wortwörtlich. Antworte ausschließlich mit "
    "dem gesprochenen Text, ohne Anführungszeichen, Erklärung oder Antwort auf den "
    "Inhalt. Wenn nichts Verständliches gesagt wird, antworte mit einem leeren Text.",
)


# --------------------------------------------------------------------------- budget


class Budget:
    """Monthly Google billing tracker, persisted to disk."""

    def __init__(self, path: Path, limit_s: int) -> None:
        self.path = path
        self.limit_s = limit_s
        self.lock = asyncio.Lock()
        self.state = {"month": self._month(), "billed_s": 0, "reserved_s": 0,
                      "google_requests": 0, "gemini_requests": 0, "skipped_silent": 0,
                      "last_backend": None,
                      "last_error": None}
        if path.exists():
            try:
                self.state.update(json.loads(path.read_text()))
            except Exception:  # noqa: BLE001
                _LOGGER.exception("Could not read state file, refusing Google until fixed")
                self.state["billed_s"] = limit_s  # fail safe: no Google
        # Reservations from a crash are kept as billed (worst case).
        self.state["billed_s"] += self.state.get("reserved_s", 0)
        self.state["reserved_s"] = 0
        self._rollover()
        self._save()

    @staticmethod
    def _month() -> str:
        return datetime.now(BILLING_TZ).strftime("%Y-%m")

    def _rollover(self) -> None:
        if self.state["month"] != self._month():
            _LOGGER.info("New billing month, resetting usage")
            self.state.update(month=self._month(), billed_s=0, reserved_s=0,
                              google_requests=0, gemini_requests=0, skipped_silent=0)

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.path)

    async def try_reserve(self, seconds: int) -> bool:
        async with self.lock:
            self._rollover()
            used = self.state["billed_s"] + self.state["reserved_s"]
            if used + seconds > self.limit_s:
                return False
            self.state["reserved_s"] += seconds
            self._save()
            return True

    async def settle(self, reserved: int, billed: int) -> None:
        async with self.lock:
            self.state["reserved_s"] = max(0, self.state["reserved_s"] - reserved)
            self.state["billed_s"] += billed
            self.state["google_requests"] += 1
            self._save()

    async def note(self, **kwargs) -> None:
        async with self.lock:
            if kwargs.pop("gemini", False):
                self.state["gemini_requests"] += 1
            if kwargs.pop("skipped", False):
                self.state["skipped_silent"] = self.state.get("skipped_silent", 0) + 1
            self.state.update(kwargs)
            self._save()

    def status(self) -> dict:
        self._rollover()
        used = self.state["billed_s"] + self.state["reserved_s"]
        return {**self.state, "limit_s": self.limit_s,
                "remaining_s": max(0, self.limit_s - used),
                "used_min": round(used / 60, 2), "limit_min": round(self.limit_s / 60, 2)}


# --------------------------------------------------------------------------- backends


class GoogleStream:
    """Streams audio to Google Cloud STT V1 while it is being recorded."""

    def __init__(self, client, max_bytes: int) -> None:
        from google.cloud import speech_v1

        self.speech_v1 = speech_v1
        self.client = client
        self.queue: asyncio.Queue = asyncio.Queue()
        self.max_bytes = max_bytes
        self.sent = 0
        self.task = asyncio.create_task(self._run())

    def feed(self, audio: bytes) -> None:
        if self.sent >= self.max_bytes:
            return
        audio = audio[: self.max_bytes - self.sent]
        self.sent += len(audio)
        self.queue.put_nowait(audio)
        if self.sent >= self.max_bytes:
            _LOGGER.warning("Audio longer than %ss, rest not sent to Google", MAX_GOOGLE_AUDIO_S)
            self.queue.put_nowait(None)

    def finish(self) -> None:
        self.queue.put_nowait(None)

    async def _requests(self):
        s = self.speech_v1
        yield s.StreamingRecognizeRequest(streaming_config=s.StreamingRecognitionConfig(
            config=s.RecognitionConfig(
                encoding=s.RecognitionConfig.AudioEncoding.LINEAR16,
                sample_rate_hertz=RATE, language_code=LANGUAGE, model=GOOGLE_MODEL),
            interim_results=False))
        while (chunk := await self.queue.get()) is not None:
            yield s.StreamingRecognizeRequest(audio_content=chunk)

    async def _run(self) -> tuple[str, int | None]:
        texts, billed = [], None
        responses = await self.client.streaming_recognize(requests=self._requests())
        async for resp in responses:
            if resp.total_billed_time:
                billed = math.ceil(resp.total_billed_time.total_seconds())
            for result in resp.results:
                if result.is_final and result.alternatives:
                    texts.append(result.alternatives[0].transcript.strip())
        return " ".join(t for t in texts if t), billed


async def gemini_transcribe(client, pcm: bytes) -> str:
    from google.genai import types

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(WIDTH)
        wav.setframerate(RATE)
        wav.writeframes(pcm)
    resp = await client.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=[GEMINI_PROMPT, types.Part.from_bytes(data=buf.getvalue(), mime_type="audio/wav")],
    )
    return (resp.text or "").strip().strip('"„“').strip()


def audioop_rms(frame: bytes) -> int:
    """RMS level of 16-bit mono PCM (audioop was removed in Python 3.13)."""
    n = len(frame) // 2
    if not n:
        return 0
    samples = struct.unpack(f"<{n}h", frame[: n * 2])
    return int(math.sqrt(sum(s * s for s in samples) / n))


# --------------------------------------------------------------------------- wyoming


class Handler(AsyncEventHandler):
    def __init__(self, info: Info, ctx: dict, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.info = info
        self.ctx = ctx
        self.converter = AudioChunkConverter(rate=RATE, width=WIDTH, channels=CHANNELS)
        self._reset()

    def _reset(self) -> None:
        self.pcm = bytearray()
        self.google: GoogleStream | None = None
        self.reserved = 0
        self.started = 0.0
        self.vad_pos = 0  # bytes of self.pcm already checked by the VAD
        self.vad_window: deque[bool] = deque(maxlen=VAD_WINDOW_FRAMES)
        self.speech = False

    def _save_debug(self, text: str) -> None:
        """Store the recording plus VAD statistics for offline tuning."""
        try:
            pcm = bytes(self.pcm)
            frames = [pcm[i:i + VAD_FRAME_BYTES]
                      for i in range(0, len(pcm) - VAD_FRAME_BYTES + 1, VAD_FRAME_BYTES)]
            flags = [self.ctx["vad"].is_speech(f, RATE) for f in frames]
            win = deque(maxlen=VAD_WINDOW_FRAMES)
            max_win = 0
            for flag in flags:
                win.append(flag)
                max_win = max(max_win, sum(win))
            rms = sorted(audioop_rms(f) for f in frames) or [0]
            stats = {"secs": round(len(pcm) / (RATE * WIDTH * CHANNELS), 2),
                     "speech_frames": sum(flags), "frames": len(flags),
                     "max_window": max_win, "rms_p50": rms[len(rms) // 2],
                     "rms_p95": rms[int(len(rms) * 0.95)], "rms_max": rms[-1],
                     "triggered": self.speech, "text": text}
            DEBUG_DIR.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime("%Y%m%d-%H%M%S")
            (DEBUG_DIR / f"{name}.raw").write_bytes(pcm)
            (DEBUG_DIR / f"{name}.json").write_text(json.dumps(stats, ensure_ascii=False))
            for old in sorted(DEBUG_DIR.glob("*.raw"))[:-DEBUG_KEEP]:
                old.unlink(missing_ok=True)
                old.with_suffix(".json").unlink(missing_ok=True)
            _LOGGER.info("DEBUG %s: %s", name, stats)
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Could not save debug recording")

    def _detect_speech(self) -> bool:
        """Run the VAD over new 30 ms frames; True once speech has started."""
        while len(self.pcm) - self.vad_pos >= VAD_FRAME_BYTES:
            frame = bytes(self.pcm[self.vad_pos:self.vad_pos + VAD_FRAME_BYTES])
            self.vad_pos += VAD_FRAME_BYTES
            self.vad_window.append(audioop_rms(frame) >= VAD_MIN_RMS
                                   and self.ctx["vad"].is_speech(frame, RATE))
            if sum(self.vad_window) >= VAD_MIN_SPEECH_FRAMES:
                return True
        return False

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info.event())
            return True
        if Transcribe.is_type(event.type):
            return True
        if AudioStart.is_type(event.type):
            self._reset()
            self.started = time.monotonic()
            return True
        if AudioChunk.is_type(event.type):
            audio = self.converter.convert(AudioChunk.from_event(event)).audio
            self.pcm.extend(audio)
            if self.google:
                self.google.feed(audio)
            elif not self.speech and self._detect_speech():
                # Only now open Google (and reserve budget); send a pre-roll so
                # the start of the first word is not lost.
                self.speech = True
                _LOGGER.debug("Speech detected after %.2fs", time.monotonic() - self.started)
                await self._start_google()
                if self.google:
                    self.google.feed(bytes(self.pcm[-VAD_PREROLL_BYTES:]))
            return True
        if AudioStop.is_type(event.type):
            text = await self._finish()
            await self.write_event(Transcript(text=text).event())
            if DEBUG_AUDIO:
                self._save_debug(text)
            self._reset()
            return False
        return True

    async def _start_google(self) -> None:
        budget: Budget = self.ctx["budget"]
        if self.ctx["google"] is None:
            return
        if not await budget.try_reserve(MAX_GOOGLE_AUDIO_S):
            _LOGGER.info("Free Google quota used up for this month, using Gemini")
            return
        self.reserved = MAX_GOOGLE_AUDIO_S
        self.google = GoogleStream(self.ctx["google"], MAX_GOOGLE_AUDIO_S * RATE * WIDTH * CHANNELS)

    async def _finish(self) -> str:
        budget: Budget = self.ctx["budget"]
        if not self.speech:
            await budget.note(skipped=True)
            _LOGGER.info("No speech in %.1fs of audio, nothing sent to Google/Gemini",
                         len(self.pcm) / (RATE * WIDTH * CHANNELS))
            return ""
        if self.google:
            self.google.finish()
            try:
                text, billed = await asyncio.wait_for(self.google.task, timeout=8)
                # V1 bills each request rounded up to 15 s; Google's reported
                # total_billed_time is the unrounded value, so never count less.
                secs = self.google.sent / (RATE * WIDTH * CHANNELS)
                billed = max(billed or 0, 15, math.ceil(secs / 15) * 15)
                await budget.settle(self.reserved, billed)
                await budget.note(last_backend="google", last_error=None)
                _LOGGER.info("Google (%.2fs, billed %ss): %s",
                             time.monotonic() - self.started, billed, text)
                return text
            except Exception as err:  # noqa: BLE001
                _LOGGER.exception("Google STT failed, falling back to Gemini")
                # The request may still have been billed: keep the full reservation.
                await budget.settle(self.reserved, self.reserved)
                await budget.note(last_error=f"google: {err}")
        if self.ctx["gemini"] is None:
            _LOGGER.error("No Gemini API key configured, cannot transcribe")
            return ""
        try:
            text = await gemini_transcribe(self.ctx["gemini"], bytes(self.pcm))
            await budget.note(gemini=True, last_backend="gemini")
            _LOGGER.info("Gemini (%.2fs): %s", time.monotonic() - self.started, text)
            return text
        except Exception as err:  # noqa: BLE001
            _LOGGER.exception("Gemini STT failed")
            await budget.note(last_error=f"gemini: {err}")
            return ""


async def status_server(budget: Budget, host: str, port: int) -> None:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5)
        except Exception:  # noqa: BLE001
            writer.close()
            return
        body = json.dumps(budget.status()).encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                     b"Content-Length: " + str(len(body)).encode() +
                     b"\r\nConnection: close\r\n\r\n" + body)
        await writer.drain()
        writer.close()

    server = await asyncio.start_server(handle, host, port)
    async with server:
        await server.serve_forever()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uri", default=env("WYOMING_URI", "tcp://127.0.0.1:10300"))
    parser.add_argument("--status-host", default=env("STATUS_HOST", "127.0.0.1"))
    parser.add_argument("--status-port", type=int, default=int(env("STATUS_PORT", "10301")))
    args = parser.parse_args()
    logging.basicConfig(level=env("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import webrtcvad

    ctx: dict = {"budget": Budget(STATE_FILE, GOOGLE_LIMIT_S), "google": None, "gemini": None,
                 "vad": webrtcvad.Vad(VAD_MODE)}
    if GOOGLE_KEY_FILE.exists():
        from google.cloud import speech_v1

        ctx["google"] = speech_v1.SpeechAsyncClient.from_service_account_file(str(GOOGLE_KEY_FILE))
        _LOGGER.info("Google Cloud STT enabled (limit %s s/month)", GOOGLE_LIMIT_S)
    else:
        _LOGGER.warning("No Google key at %s, using Gemini only", GOOGLE_KEY_FILE)
    if GEMINI_API_KEY:
        from google import genai

        ctx["gemini"] = genai.Client(api_key=GEMINI_API_KEY)
        _LOGGER.info("Gemini fallback enabled (%s)", GEMINI_MODEL)
    else:
        _LOGGER.warning("No GEMINI_API_KEY set, no fallback")

    attribution = Attribution(name="Google", url="https://cloud.google.com/speech-to-text")
    lang = LANGUAGE.split("-")[0]
    info = Info(asr=[AsrProgram(
        name="stt-proxy", description="Google Cloud STT (free tier) with Gemini fallback",
        attribution=attribution, installed=True, version="1.0.0",
        # Auto gain amplifies room noise during silence until the VAD sees "speech".
        prefers_auto_gain_enabled=False,
        models=[AsrModel(name="google-free-tier", description="Google Cloud STT / Gemini",
                         attribution=attribution, installed=True, languages=[lang],
                         version="1.0.0")])])

    server = AsyncServer.from_uri(args.uri)
    _LOGGER.info("Wyoming on %s, status on http://%s:%s", args.uri, args.status_host, args.status_port)
    await asyncio.gather(
        server.run(partial(Handler, info, ctx)),
        status_server(ctx["budget"], args.status_host, args.status_port),
    )


if __name__ == "__main__":
    asyncio.run(main())
