#!/usr/bin/env python3
"""llm-router: gibt sich gegenüber Home Assistant als Ollama-Server aus und leitet
Chat-Anfragen an kostenlose Anbieter weiter (Kette, erster freier gewinnt):

    Groq gpt-oss-120b -> Groq gpt-oss-20b -> Gemini flash-lite

- Übersetzt Ollama-/api/chat <-> OpenAI-chat/completions (inkl. Tool-Calls).
- Überspringt Groq-Modelle, deren Minuten-/Tageskontingent nicht mehr reicht
  (Header + eigener 24-h-Zähler in /data/usage.json), statt in 429 zu laufen.
- Runde 2 eines Befehls (Tool-Ergebnis -> Antwort) geht an dasselbe Modell wie Runde 1.
- Gemini-Gedanken-Signaturen werden zwischengespeichert und wieder eingesetzt, weil
  HA sie nicht zurückschickt.

Endpunkte: /api/tags, /api/version, /api/show, /api/chat, /status
"""
import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field

import aiohttp
from aiohttp import web


_LOGGER = logging.getLogger("llm-router")


def env(name, default):
    return os.environ.get(name, default)


LISTEN_HOST = env("LISTEN_HOST", "127.0.0.1")
LISTEN_PORT = int(env("LISTEN_PORT", "11434"))
MODEL_NAME = env("MODEL_NAME", "router:latest")  # so heißt das Modell in HA
CHAIN = [c.strip() for c in env(
    "CHAIN", "groq:openai/gpt-oss-120b,groq:openai/gpt-oss-20b,gemini:gemini-3.1-flash-lite"
).split(",") if c.strip()]
GROQ_URL = env("GROQ_URL", "https://api.groq.com/openai/v1")
GEMINI_URL = env("GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/openai")
GROQ_KEY_FILE = env("GROQ_KEY_FILE", "/secrets/groq_key")
GEMINI_API_KEY = env("GEMINI_API_KEY", "").strip()
GROQ_TIMEOUT = float(env("GROQ_TIMEOUT", "5"))
GEMINI_TIMEOUT = float(env("GEMINI_TIMEOUT", "12"))
COOLDOWN_S = float(env("COOLDOWN_SECONDS", "30"))  # Groq-Modell nach Timeout/5xx so lange überspringen
# Tool-Runden früherer Befehle: notes = als Textnotiz (Standard), text = nur Antworttext, full = unverändert
HISTORY_MODE = env("HISTORY_MODE", "notes")
NOTE_RESULT_CHARS = int(env("NOTE_RESULT_CHARS", "300"))  # Tool-Ergebnis in der Notiz höchstens so lang
GROQ_TPD = int(env("GROQ_TOKENS_PER_DAY", "195000"))      # Limit 200K, etwas Puffer
GROQ_RPD = int(env("GROQ_REQUESTS_PER_DAY", "980"))       # Limit 1000
GROQ_TPM = int(env("GROQ_TOKENS_PER_MINUTE", "8000"))
REASONING = {"groq": env("GROQ_REASONING_EFFORT", "low"),
             "gemini": env("GEMINI_REASONING_EFFORT", "minimal")}
MAX_TOKENS = int(env("MAX_TOKENS", "1024"))
STATE_FILE = env("STATE_FILE", "/data/usage.json")
LAST_REQUEST_FILE = env("LAST_REQUEST_FILE", "/data/last_request.json")  # leer = aus
# Gemini akzeptiert diese Signatur, wenn die echte fehlt (dokumentierter Platzhalter)
GEMINI_DUMMY_SIGNATURE = "skip_thought_signature_validator"


# --------------------------------------------------------------------------
# Kontingente
# --------------------------------------------------------------------------
@dataclass
class Backend:
    spec: str
    provider: str
    model: str
    calls: int = 0
    fails: int = 0
    skipped: int = 0
    tokens_log: list = field(default_factory=list)   # [(ts, tokens)] der letzten 24 h
    minute_log: list = field(default_factory=list)   # [(ts, tokens)] der letzten 60 s
    tpm_remaining: int | None = None
    tpm_reset_at: float = 0.0
    blocked_until: float = 0.0
    block_reason: str = ""
    last_error: str = ""
    last_latency: float | None = None
    last_prompt_tokens: int = 0
    cached_tokens: int = 0

    def prune(self, now):
        self.tokens_log = [x for x in self.tokens_log if now - x[0] < 86400]
        self.minute_log = [x for x in self.minute_log if now - x[0] < 60]

    def tokens_24h(self):
        return sum(t for _, t in self.tokens_log)

    def why_not(self, need, now):
        """Grund, warum dieses Modell gerade übersprungen wird (oder None)."""
        if self.blocked_until > now:
            return f"gesperrt ({self.block_reason}) noch {self.blocked_until - now:.0f}s"
        if self.provider != "groq":
            return None
        self.prune(now)
        if self.tokens_24h() + need > GROQ_TPD:
            return f"Tageskontingent ({self.tokens_24h()} Tokens/24h)"
        if len(self.tokens_log) >= GROQ_RPD:
            return "Tages-Anfragen"
        used_minute = sum(t for _, t in self.minute_log)
        if used_minute + need > GROQ_TPM:
            return f"Minutenkontingent ({used_minute} Tokens/60s)"
        if self.tpm_remaining is not None and now < self.tpm_reset_at and self.tpm_remaining < need:
            return f"Minutenkontingent laut Groq ({self.tpm_remaining} frei)"
        return None

    def note_usage(self, tokens, now):
        self.tokens_log.append((now, tokens))
        self.minute_log.append((now, tokens))

    def status(self, now):
        self.prune(now)
        return {"model": self.spec, "calls": self.calls, "fails": self.fails,
                "skipped": self.skipped, "tokens_24h": self.tokens_24h(),
                "requests_24h": len(self.tokens_log),
                "blocked_for_s": max(0, round(self.blocked_until - now)),
                "block_reason": self.block_reason if self.blocked_until > now else "",
                "last_latency_s": self.last_latency, "last_prompt_tokens": self.last_prompt_tokens,
                "cached_tokens_since_start": self.cached_tokens,
                "last_error": self.last_error}


_JUNK = re.compile(r"\*{2,}|\\|…|\.\.\.|[​‌‍﻿]")


def clean_answer(text):
    """gpt-oss (reasoning low) setzt manchmal einen abgebrochenen Ansatz voran:
    'Licht wieder **\\***?​\n\n\n\nLicht wieder eingeschaltet.' -> nur der saubere Absatz.
    Außerdem schmale/geschützte Leerzeichen ('30 %') -> normales Leerzeichen."""
    text = text.replace(" ", " ").replace("\xa0", " ")
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if len(paras) > 1:
        good = [p for p in paras if not _JUNK.search(p)]
        if good:
            paras = good
    text = "\n\n".join(paras)
    text = re.sub(r"\[ausgeführt:[^\]]*\]", "", text)   # falls das Modell die Verlaufsnotiz nachahmt
    text = text.replace("‑", "-")                   # geschützter Bindestrich ('Stehlampe‑Licht')
    text = re.sub(r"[​‌‍﻿­]", "", text)
    return text.replace("**", "").strip()


def format_call(fn):
    """{'name': 'HassTurnOff', 'arguments': {...}} -> 'HassTurnOff(area=Arbeitszimmer, domain=light)'."""
    args = fn.get("arguments") or {}
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"args": args}
    parts = []
    for k, v in (args.items() if isinstance(args, dict) else []):
        if isinstance(v, list):
            v = ",".join(str(x) for x in v)
        parts.append(f"{k}={v}")
    return f"{fn.get('name')}({', '.join(parts)})"


def summarize_result(content):
    """Tool-Ergebnis (JSON von HA) kurz als Text für die Verlaufsnotiz."""
    try:
        res = json.loads(content or "")
    except ValueError:
        return (content or "")[:NOTE_RESULT_CHARS]
    if isinstance(res, dict) and res.get("error") and res.get("error") is not True:
        return f"Fehler: {str(res['error'])[:NOTE_RESULT_CHARS]}"
    data = res.get("data", res) if isinstance(res, dict) else res
    if isinstance(data, dict) and data.get("response_type") in ("action_done", "query_answer", "error"):
        inner = data.get("data") or {}
        ok = ", ".join(x.get("name", "") for x in inner.get("success") or [])
        bad = ", ".join(x.get("name", "") for x in inner.get("failed") or [])
        speech = ((data.get("speech") or {}).get("plain") or {}).get("speech")
        txt = "; ".join(x for x in (f"Erfolg: {ok}" if ok else "", f"fehlgeschlagen: {bad}" if bad else "",
                                    speech or "") if x)
        return (txt or data["response_type"])[:NOTE_RESULT_CHARS]
    text = json.dumps(data, ensure_ascii=False)
    return text if len(text) <= NOTE_RESULT_CHARS else text[:NOTE_RESULT_CHARS] + "…"


def tool_schemas(tools):
    """{tool_name: properties} aus der Tool-Liste von HA."""
    out = {}
    for t in tools or []:
        fn = t.get("function") or {}
        out[fn.get("name")] = (fn.get("parameters") or {}).get("properties") or {}
    return out


def match_enum(value, options):
    """'sams' / 'Sams Konto' -> 'Sam'; nichts Passendes -> None."""
    if value in options:
        return value
    v = str(value or "").strip().lower()
    if not v:
        return None
    for o in options:
        if str(o).lower() == v:
            return o
    hits = [o for o in options if str(o).lower() in v or v.startswith(str(o).lower())]
    return hits[0] if len(hits) == 1 else None


def normalize_args(args, props):
    """Einzelwert -> Liste, wo das Schema ein Array verlangt (z. B. domain: "light").
    Auswahlfelder (enum, z. B. Skript-Feld konto): Wert auf eine Option abbilden
    ('Sams' -> 'Sam'), leer oder unpassend -> Feld weglassen (HA würde es ablehnen).
    null-Werte werden immer weggelassen."""
    if not isinstance(args, dict):
        return {}
    if not props:
        return args
    fixed = {}
    for k, v in args.items():
        if v is None:
            continue           # "suche": null -> weglassen (HA lehnt None bei Textfeldern ab)
        p = props.get(k) or {}
        if p.get("type") == "array" and v is not None and not isinstance(v, list):
            v = [v]
        if isinstance(p.get("enum"), list) and not isinstance(v, list):
            m = match_enum(v, p["enum"])
            if m is None:
                if v not in (None, ""):
                    _LOGGER.info("Feld %s=%r passt zu keiner Option %s, weggelassen", k, v, p["enum"])
                continue
            v = m
        fixed[k] = v
    return fixed


def relax_tools(tools):
    """Kopie der Tools für Groq (prüft Tool-Argumente streng gegen das Schema):
    Array-Felder akzeptieren auch einen Einzelwert, Auswahlfelder freien Text,
    optionale Felder auch null (gpt-oss schickt z. B. "suche": null) – normalize_args
    räumt danach auf."""
    relaxed = copy.deepcopy(tools)
    for t in relaxed:
        params = (t.get("function") or {}).get("parameters") or {}
        props = params.get("properties") or {}
        required = set(params.get("required") or [])
        for k, p in list(props.items()):
            relax_one(props, k, p)
            if k not in required and isinstance(props[k], dict):
                props[k] = allow_null(props[k])
    return relaxed


def allow_null(p):
    """Schema p zusätzlich null erlauben (description bleibt außen)."""
    inner = {kk: vv for kk, vv in p.items() if kk != "description"}
    if not inner:
        return p
    new = {"anyOf": (inner["anyOf"] if list(inner) == ["anyOf"] else [inner]) + [{"type": "null"}]}
    if p.get("description"):
        new["description"] = p["description"]
    return new


def relax_one(props, k, p):
    """Ein Feld lockern (in place)."""
    if isinstance(p, dict) and p.get("type") == "string" and isinstance(p.get("enum"), list):
        # Groq lehnt "" oder "Sams" sonst mit 400 ab; Optionen bleiben als Text sichtbar,
        # normalize_args bildet den Wert danach auf eine Option ab.
        opts = ", ".join(str(o) for o in p["enum"])
        desc = (p.get("description") or "").rstrip(". ")
        props[k] = {"type": "string",
                    "description": f"{desc}. Erlaubte Werte: {opts}" if desc else f"Erlaubte Werte: {opts}"}
    elif isinstance(p, dict) and p.get("type") == "array":
        single = dict(p.get("items") or {})
        arr = {kk: vv for kk, vv in p.items() if kk != "description"}
        new = {"anyOf": [single, arr]} if single else {"anyOf": [{"type": "string"}, arr]}
        if p.get("description"):
            new["description"] = p["description"]
        props[k] = new


def parse_duration(s):
    """Groq-Header wie '1m2.5s', '34.2s', '120ms' -> Sekunden."""
    if not s:
        return 0.0
    total, num = 0.0, ""
    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isdigit() or ch == ".":
            num += ch
        elif s.startswith("ms", i):
            total += float(num or 0) / 1000
            num = ""
            i += 1
        else:
            mult = {"h": 3600, "m": 60, "s": 1}.get(ch)
            if mult:
                total += float(num or 0) * mult
                num = ""
        i += 1
    return total + (float(num) if num else 0.0)


class Router:
    def __init__(self):
        self.backends = []
        for spec in CHAIN:
            provider, _, model = spec.partition(":")
            self.backends.append(Backend(spec, provider, model))
        self.groq_key = ""
        try:
            with open(GROQ_KEY_FILE) as f:
                self.groq_key = f.read().strip()
        except OSError:
            _LOGGER.warning("Kein Groq-Key unter %s", GROQ_KEY_FILE)
        self.sticky = {}       # Schlüssel der Tool-Calls -> (spec, extra_contents, ts)
        self.session = None
        self.started = time.time()
        self.requests = 0
        self.errors = 0
        self.last = {}
        self.tokens_per_char = 0.18   # gpt-oss: ~1573 Tokens / ~8900 Zeichen beim echten HA-Prompt
        self._load()

    # ---------------- Zustand ----------------
    def _load(self):
        try:
            with open(STATE_FILE) as f:
                data = json.load(f)
        except (OSError, ValueError):
            return
        for b in self.backends:
            saved = data.get(b.spec) or {}
            b.tokens_log = [tuple(x) for x in saved.get("tokens_log", [])]
            b.blocked_until = saved.get("blocked_until", 0.0)
            b.block_reason = saved.get("block_reason", "")
        _LOGGER.info("Zähler geladen aus %s", STATE_FILE)

    def _save(self):
        data = {b.spec: {"tokens_log": b.tokens_log, "blocked_until": b.blocked_until,
                         "block_reason": b.block_reason} for b in self.backends}
        tmp = STATE_FILE + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump(data, f)
            os.replace(tmp, STATE_FILE)
        except OSError as err:
            _LOGGER.warning("Konnte %s nicht schreiben: %s", STATE_FILE, err)

    def key_for(self, provider):
        return self.groq_key if provider == "groq" else GEMINI_API_KEY

    # ---------------- Übersetzung ----------------
    @staticmethod
    def call_key(tool_calls):
        norm = [(tc.get("function", {}).get("name"),
                 json.dumps(tc.get("function", {}).get("arguments") or {}, sort_keys=True))
                for tc in tool_calls]
        return hashlib.sha1(json.dumps(norm).encode()).hexdigest()

    @staticmethod
    def fix_tool_name(name, tool_names):
        """HA trägt lokal ausgeführte Befehle als 'HassTurnOn' in den Verlauf ein, die Tools
        heißen aber 'intent__HassTurnOn'. Sonst ahmt das Modell den kurzen Namen nach und
        Groq lehnt den Aufruf ab (400 tool_use_failed)."""
        if not tool_names or name in tool_names:
            return name
        matches = [t for t in tool_names if t.endswith("__" + str(name))]
        return matches[0] if len(matches) == 1 else name

    @staticmethod
    def prune_history(messages, mode="notes"):
        """Tool-Runden früherer Befehle (vor der letzten Nutzer-Nachricht) umschreiben.
        Mit echten alten Tool-Runden im Verlauf liefert gpt-oss oft kaputte Antworten
        ('Licht wieder **\\***?...'), getestet 2026-11-09: 7/7 kaputt.
          notes: als Textnotiz an die Antwort hängen (3/3 sauber, Link/Titel bleiben erhalten)
          text:  nur den gesprochenen Text behalten (3/3 sauber)
        Tool-Runden im aktuellen Befehl bleiben unverändert (mehrstufige Ketten funktionieren)."""
        last_user = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
        out, calls, results = [], [], []

        def flush(text):
            note = ""
            if mode == "notes" and calls:
                parts = []
                for k, c in enumerate(calls):
                    r = results[k] if k < len(results) else None
                    parts.append(c + (f" -> {r}" if r else ""))
                note = "[ausgeführt: " + "; ".join(parts) + "]"
            content = "\n".join(x for x in ((text or "").strip(), note) if x)
            if content:
                out.append({"role": "assistant", "content": content})
            calls.clear()
            results.clear()

        for i, m in enumerate(messages):
            role = m.get("role")
            if i >= last_user or role in ("system", "user"):
                if calls and role == "user":
                    flush("")          # Befehl ohne abschließenden Text
                out.append(m)
                continue
            if role == "assistant":
                for tc in m.get("tool_calls") or []:
                    calls.append(format_call(tc.get("function") or {}))
                if not m.get("tool_calls"):
                    flush(m.get("content"))
                elif (m.get("content") or "").strip():
                    out.append({"role": "assistant", "content": m["content"]})
            elif role == "tool":
                results.append(summarize_result(m.get("content")))
        return out

    def to_openai(self, messages, provider, tool_names=None, schemas=None):
        out, pending_ids = [], []
        schemas = schemas or {}
        if HISTORY_MODE in ("notes", "text"):
            messages = self.prune_history(messages, HISTORY_MODE)
        for mi, m in enumerate(messages):
            role = m.get("role")
            if role == "assistant":
                msg = {"role": "assistant", "content": m.get("content") or ""}
                tcs = m.get("tool_calls") or []
                if tcs:
                    extras = (self.sticky.get(self.call_key(tcs)) or (None, None, 0))[1] or []
                    msg["tool_calls"] = []
                    pending_ids = []
                    for j, tc in enumerate(tcs):
                        fn = tc.get("function", {})
                        name = self.fix_tool_name(fn.get("name"), tool_names)
                        args = fn.get("arguments")
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except ValueError:
                                args = {}
                        # lokal ausgeführte Befehle stehen mit "domain": "light" statt ["light"] im Verlauf
                        args = normalize_args(args, schemas.get(name))
                        call = {"id": f"call_{mi}_{j}", "type": "function",
                                "function": {"name": name,
                                             "arguments": json.dumps(args, ensure_ascii=False)}}
                        if provider == "gemini":
                            extra = extras[j] if j < len(extras) else None
                            if extra:
                                call["extra_content"] = extra
                            elif j == 0:
                                call["extra_content"] = {"google": {
                                    "thought_signature": GEMINI_DUMMY_SIGNATURE}}
                        msg["tool_calls"].append(call)
                        pending_ids.append(call["id"])
                    if not msg["content"]:
                        msg["content"] = None
                out.append(msg)
            elif role == "tool":
                tc_id = pending_ids.pop(0) if pending_ids else f"call_{mi}_x"
                out.append({"role": "tool", "tool_call_id": tc_id, "content": m.get("content") or ""})
            else:
                out.append({"role": role or "user", "content": m.get("content") or ""})
        return out

    # ---------------- Anfrage ----------------
    async def call_backend(self, b, messages, tools):
        schemas = tool_schemas(tools)
        body = {"model": b.model,
                "messages": self.to_openai(messages, b.provider, set(schemas), schemas),
                "max_tokens": MAX_TOKENS}
        if tools:
            # Groq prüft Tool-Argumente streng; "domain": "light" statt ["light"] wäre ein 400.
            # Darum dort "Wert oder Liste" erlauben, normalize_args macht danach wieder eine Liste daraus.
            body["tools"] = relax_tools(tools) if b.provider == "groq" else tools
            body["tool_choice"] = "auto"
        if REASONING.get(b.provider):
            body["reasoning_effort"] = REASONING[b.provider]
        base = GROQ_URL if b.provider == "groq" else GEMINI_URL
        timeout = GROQ_TIMEOUT if b.provider == "groq" else GEMINI_TIMEOUT
        headers = {"Authorization": f"Bearer {self.key_for(b.provider)}"}
        t0 = time.perf_counter()
        async with self.session.post(f"{base}/chat/completions", json=body, headers=headers,
                                     timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            text = await r.text()
            dt = time.perf_counter() - t0
            return r.status, r.headers, text, dt

    def cool_down(self, b, reason):
        """Hängt/stört ein Groq-Modell, kurz überspringen – sonst wartet Runde 2 noch einmal darauf.
        Gemini ist das letzte Glied und wird nie gesperrt."""
        if b.provider == "groq" and COOLDOWN_S > 0:
            b.blocked_until = time.time() + COOLDOWN_S
            b.block_reason = reason

    def note_headers(self, b, headers, now):
        rem = headers.get("x-ratelimit-remaining-tokens")
        if rem is not None:
            try:
                b.tpm_remaining = int(float(rem))
                b.tpm_reset_at = now + parse_duration(headers.get("x-ratelimit-reset-tokens"))
            except ValueError:
                pass

    async def chat(self, messages, tools):
        now = time.time()
        raw = len(json.dumps(messages, ensure_ascii=False)) + len(json.dumps(tools or []))
        # Zeichen -> Tokens, lernt aus den echten prompt_tokens (Startwert passt zum HA-Prompt)
        est = int(raw * self.tokens_per_char) + 150
        # Jede Runde (auch Runde 2 nach einem Tool-Ergebnis) startet beim schnellsten freien
        # Modell. Wechsel zwischen Modellen sind unkritisch: Gemini-Signaturen kommen aus
        # self.sticky bzw. als Platzhalter, Groq braucht keine.
        tried = []
        for b in self.backends:
            reason = b.why_not(est, now)
            if reason:
                b.skipped += 1
                tried.append(f"{b.spec}: {reason}")
                continue
            if not self.key_for(b.provider):
                tried.append(f"{b.spec}: kein Schlüssel")
                continue
            for attempt in range(2 if b.provider == "gemini" else 1):
                b.calls += 1
                try:
                    status, headers, text, dt = await self.call_backend(b, messages, tools)
                except (asyncio.TimeoutError, aiohttp.ClientError) as err:
                    b.fails += 1
                    b.last_error = f"{type(err).__name__}: {err}"[:200]
                    tried.append(f"{b.spec}: {b.last_error}")
                    self.cool_down(b, "Timeout/Verbindung")
                    break
                now = time.time()
                self.note_headers(b, headers, now)
                if status == 200:
                    resp = json.loads(text)
                    usage = resp.get("usage") or {}
                    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                    tokens = usage.get("total_tokens") or est
                    # laut Groq zählen gecachte Tokens nicht zum Rate-Limit
                    b.note_usage(max(0, tokens - cached) if b.provider == "groq" else tokens, now)
                    b.cached_tokens += cached
                    b.last_latency = round(dt, 3)
                    b.last_prompt_tokens = usage.get("prompt_tokens") or 0
                    if b.provider == "groq" and b.last_prompt_tokens and raw:
                        ratio = b.last_prompt_tokens / raw
                        self.tokens_per_char = 0.8 * self.tokens_per_char + 0.2 * ratio
                    self._save()
                    msg = (resp.get("choices") or [{}])[0].get("message") or {}
                    if not msg.get("tool_calls") and not clean_answer(msg.get("content") or ""):
                        # gpt-oss liefert gelegentlich nur Denktext -> HA bekäme eine leere Antwort
                        b.fails += 1
                        b.last_error = "leere Antwort"
                        tried.append(f"{b.spec}: leere Antwort")
                        break
                    return b, resp, dt, tried
                b.fails += 1
                b.last_error = f"HTTP {status}: {text[:200]}"
                tried.append(f"{b.spec}: HTTP {status}")
                if status == 429:
                    wait = parse_duration(headers.get("retry-after", "") + "s") or 60
                    if "per day" in text or "TPD" in text or "RPD" in text:
                        wait = max(wait, 600)
                    b.blocked_until = now + wait
                    b.block_reason = "429"
                    b.note_usage(0, now)
                    self._save()
                    break
                if status >= 500 and attempt == 0 and b.provider == "gemini":
                    await asyncio.sleep(1)
                    continue
                if status >= 500:
                    self.cool_down(b, f"HTTP {status}")
                break
        raise RuntimeError("Kein Modell verfügbar: " + " | ".join(tried))

    def to_ollama(self, b, resp, tools=None):
        schemas = tool_schemas(tools)
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        content = clean_answer(msg.get("content") or "")
        out = {"role": "assistant", "content": content}
        tcs = msg.get("tool_calls") or []
        if tcs:
            out["tool_calls"] = []
            extras = []
            for tc in tcs:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                args = normalize_args(args, schemas.get(fn.get("name")))
                out["tool_calls"].append({"function": {"name": fn.get("name"), "arguments": args}})
                extras.append(tc.get("extra_content"))
            key = self.call_key(out["tool_calls"])
            self.sticky[key] = (b.spec, extras, time.time())
            if len(self.sticky) > 200:
                cutoff = time.time() - 900
                self.sticky = {k: v for k, v in self.sticky.items() if v[2] > cutoff}
        return out


# --------------------------------------------------------------------------
# HTTP (Ollama-API)
# --------------------------------------------------------------------------
def iso_now():
    return time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime())


MODEL_INFO = {"name": MODEL_NAME, "model": MODEL_NAME, "modified_at": "2026-11-09T00:00:00Z",
              "size": 0, "digest": "0" * 64,
              "details": {"parent_model": "", "format": "remote", "family": "router",
                          "families": ["router"], "parameter_size": "remote",
                          "quantization_level": "none"}}


async def h_tags(request):
    return web.json_response({"models": [MODEL_INFO]})


async def h_version(request):
    return web.json_response({"version": "0.6.2"})


async def h_show(request):
    return web.json_response({"modelfile": "", "parameters": "", "template": "",
                              "details": MODEL_INFO["details"], "capabilities": ["completion", "tools"],
                              "model_info": {}})


async def h_chat(request):
    router: Router = request.app["router"]
    try:
        body = await request.json()
    except ValueError:
        return web.json_response({"error": "invalid json"}, status=400)
    messages = body.get("messages") or []
    tools = body.get("tools") or None
    stream = body.get("stream", True)
    router.requests += 1
    if LAST_REQUEST_FILE:  # zur Diagnose: was schickt HA wirklich? (wird jedes Mal überschrieben)
        try:
            with open(LAST_REQUEST_FILE, "w") as f:
                json.dump({"messages": messages, "tools": tools}, f, ensure_ascii=False, indent=1)
        except OSError:
            pass
    t0 = time.perf_counter()
    try:
        b, resp, dt, tried = await router.chat(messages, tools)
    except Exception as err:  # alles fehlgeschlagen
        router.errors += 1
        router.last = {"time": iso_now(), "error": str(err)[:500]}
        _LOGGER.error("Anfrage fehlgeschlagen: %s", err)
        return web.json_response({"error": str(err)[:500]}, status=502)
    msg = router.to_ollama(b, resp, tools)
    usage = resp.get("usage") or {}
    total = time.perf_counter() - t0
    calls = ", ".join(tc["function"]["name"] for tc in msg.get("tool_calls", [])) or "-"
    router.last = {"time": iso_now(), "model": b.spec, "latency_s": round(total, 3),
                   "tokens": usage.get("total_tokens"), "tool_calls": calls, "fallbacks": tried}
    _LOGGER.info("%s %.2fs %s Tok, Tools: %s%s%s", b.spec, total, usage.get("total_tokens"),
                 calls, f" | Antwort: {msg['content'][:200]!r}" if msg.get("content") else "",
                 f" | übersprungen: {'; '.join(tried)}" if tried else "")
    router.last["answer"] = (msg.get("content") or "")[:200]
    base = {"model": body.get("model") or MODEL_NAME, "created_at": iso_now()}
    final = {**base, "message": {"role": "assistant", "content": ""}, "done": True,
             "done_reason": "stop", "total_duration": int(total * 1e9),
             "prompt_eval_count": usage.get("prompt_tokens") or 0,
             "eval_count": usage.get("completion_tokens") or 0}
    if not stream:
        final["message"] = msg
        return web.json_response(final)
    out = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
    await out.prepare(request)
    await out.write((json.dumps({**base, "message": msg, "done": False}, ensure_ascii=False) + "\n").encode())
    await out.write((json.dumps(final) + "\n").encode())
    await out.write_eof()
    return out


async def h_status(request):
    router: Router = request.app["router"]
    now = time.time()
    return web.json_response({"uptime_s": round(now - router.started), "requests": router.requests,
                              "errors": router.errors, "last": router.last,
                                            "tokens_per_char": round(router.tokens_per_char, 3),
                              "backends": [b.status(now) for b in router.backends]})


async def on_startup(app):
    app["router"].session = aiohttp.ClientSession()


async def on_cleanup(app):
    await app["router"].session.close()


def make_app():
    app = web.Application(client_max_size=8 * 1024 * 1024)
    app["router"] = Router()
    app.router.add_get("/", lambda r: web.Response(text="Ollama is running"))
    app.router.add_get("/api/tags", h_tags)
    app.router.add_get("/api/version", h_version)
    app.router.add_post("/api/show", h_show)
    app.router.add_post("/api/chat", h_chat)
    app.router.add_get("/status", h_status)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    return app


if __name__ == "__main__":
    logging.basicConfig(level=env("LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _LOGGER.info("Kette: %s", " -> ".join(CHAIN))
    web.run_app(make_app(), host=LISTEN_HOST, port=LISTEN_PORT, access_log=None)
