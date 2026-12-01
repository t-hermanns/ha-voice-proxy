#!/usr/bin/env python3
"""LLM-Latenzmessung für HA Assist: Gemini flash-lite vs. Groq (Free Tier).

Baut den Prompt der HA-Assist-API nach (16 Entitäten, Intent-Tools, ein Skript
mit Feldern) und misst pro Testbefehl beide Runden:
  Runde 1: Befehl -> Tool-Call
  Runde 2: Tool-Ergebnis -> gesprochene Antwort
Nur Standardbibliothek. Ändert nichts an Home Assistant.

Aufruf (auf dem Pi):
  GEMINI_API_KEY=$(docker exec voice-proxy-llm printenv GEMINI_API_KEY) \
    python3 bench.py --runs 2 --out results.json
Optionen: --models gemini,gpt-oss-120b,...  --cases 1,2,6  --list-models
"""
import argparse
import collections
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime

# --------------------------------------------------------------------------
# Anbieter / Modelle
# --------------------------------------------------------------------------
GROQ_URL = "https://api.groq.com/openai/v1"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

# Free-Tier-Grenzen laut Groq-Konsole (Screenshot 2026-11-09).
# tpm_budget/rpm_budget = was das Skript sich selbst erlaubt (etwas Puffer).
MODELS = {
    "gemini": dict(provider="gemini", model="gemini-3.1-flash-lite",
                   reasoning_effort="minimal", rpm_budget=10, tpm_budget=200_000,
                   limits=None),
    "gpt-oss-120b": dict(provider="groq", model="openai/gpt-oss-120b",
                         reasoning_effort="low", rpm_budget=25, tpm_budget=7_500,
                         limits=dict(rpm=30, rpd=1000, tpm=8000, tpd=200_000)),
    "gpt-oss-20b": dict(provider="groq", model="openai/gpt-oss-20b",
                        reasoning_effort="low", rpm_budget=25, tpm_budget=7_500,
                        limits=dict(rpm=30, rpd=1000, tpm=8000, tpd=200_000)),
    "qwen3.8-27b": dict(provider="groq", model="qwen/qwen3.8-27b",
                        reasoning_effort="none", rpm_budget=25, tpm_budget=7_500,
                        limits=dict(rpm=30, rpd=1000, tpm=8000, tpd=200_000)),
}


def load_keys():
    keys = {"gemini": os.environ.get("GEMINI_API_KEY", "").strip()}
    path = os.path.expanduser(os.environ.get("GROQ_KEY_FILE", "../secrets/groq_key"))
    try:
        with open(path) as f:
            keys["groq"] = f.read().strip()
    except OSError:
        keys["groq"] = ""
    return keys


# --------------------------------------------------------------------------
# Nachgebautes Smart Home
# --------------------------------------------------------------------------
# (Name, Domain, Bereich, Etage, Zustand)
ENTITIES = [
    ("Stehlampe", "light", "Wohnzimmer", "Erdgeschoss", "on"),
    ("Deckenlicht Wohnzimmer", "light", "Wohnzimmer", "Erdgeschoss", "off"),
    ("Rollo Wohnzimmer", "cover", "Wohnzimmer", "Erdgeschoss", "open"),
    ("Fernseher", "media_player", "Wohnzimmer", "Erdgeschoss", "playing"),
    ("Heizung Wohnzimmer", "climate", "Wohnzimmer", "Erdgeschoss", "heat"),
    ("Küchenlicht", "light", "Küche", "Erdgeschoss", "off"),
    ("Kaffeemaschine", "switch", "Küche", "Erdgeschoss", "off"),
    ("Flurlicht", "light", "Flur", "Erdgeschoss", "on"),
    ("Haustür", "lock", "Flur", "Erdgeschoss", "locked"),
    ("Schlafzimmerlicht", "light", "Schlafzimmer", "Obergeschoss", "off"),
    ("Rollo Schlafzimmer", "cover", "Schlafzimmer", "Obergeschoss", "open"),
    ("Badlicht", "light", "Bad", "Obergeschoss", "off"),
    ("Heizung Bad", "climate", "Bad", "Obergeschoss", "heat"),
    ("Schreibtischlampe", "light", "Arbeitszimmer", "Obergeschoss", "off"),
    ("Drucker", "switch", "Arbeitszimmer", "Obergeschoss", "off"),
    ("Außentemperatur", "sensor", "Außen", "Erdgeschoss", "8.5 °C"),
]

INSTRUCTIONS = ("Du bist ein Sprachassistent für Home Assistant. Antworte immer auf Deutsch, "
                "kurz, in höchstens einem Satz, ohne Markdown.")


def system_prompt():
    """Angelehnt an den Prompt der HA-Assist-LLM-API."""
    lines = [
        INSTRUCTIONS,
        "",
        f"Current time is {datetime.now():%H:%M:%S}. Today's date is {datetime.now():%Y-%m-%d}.",
        "You are in area Wohnzimmer (floor Erdgeschoss) and all generic commands like "
        "'turn on the lights' should target this area.",
        "When controlling Home Assistant always call the intent tools. Use HassTurnOn to lock "
        "and HassTurnOff to unlock a lock. When controlling a device, prefer passing just name "
        "and domain. When controlling an area, prefer passing just area name and domain.",
        "When a user asks to turn on all devices of a specific type, ask user to specify an "
        "area, unless there is only one device of that type.",
        "You ARE equipped to answer questions about the current state of the home using the "
        "`GetLiveContext` tool. This is a primary function. Do not state that you lack the "
        "functionality if the question requires live data.",
        "If the user asks about device existence/type (e.g., \"Do I have lights in the "
        "bedroom?\"): Answer from the static context below.",
        "If the user asks about the CURRENT state, value, or mode (e.g., \"Is the lock "
        "locked?\", \"Is the fan on?\", \"What mode is the thermostat in?\", \"What is the "
        "temperature outside?\"): Recognize this requires live data. You MUST call "
        "`GetLiveContext` to get the current state. Do not answer from the static context.",
        "Static Context: An overview of the areas and the devices in this smart home:",
    ]
    for name, domain, area, _floor, _state in ENTITIES:
        lines += [f"- names: {name}", f"  domain: {domain}", f"  areas: {area}"]
    return "\n".join(lines)


def live_context():
    lines = ["Live Context: An overview of the areas and the devices in this smart home:"]
    for name, domain, area, _floor, state in ENTITIES:
        lines += [f"- names: {name}", f"  domain: {domain}", f"  state: '{state}'",
                  f"  areas: {area}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Tools (wie HA sie aus den Intents erzeugt)
# --------------------------------------------------------------------------
def _target(extra=None, required=None):
    props = {
        "name": {"type": "string"},
        "area": {"type": "string"},
        "floor": {"type": "string"},
        "domain": {"type": "array", "items": {"type": "string"}},
        "device_class": {"type": "array", "items": {"type": "string"}},
    }
    props.update(extra or {})
    schema = {"type": "object", "properties": props}
    if required:
        schema["required"] = required
    return schema


def _tool(name, description, params):
    return {"type": "function",
            "function": {"name": name, "description": description, "parameters": params}}


TOOLS = [
    _tool("HassTurnOn", "Turns on/opens/presses a device or entity. For locks, this performs "
          "a 'lock' action.", _target()),
    _tool("HassTurnOff", "Turns off/closes a device or entity. For locks, this performs an "
          "'unlock' action.", _target()),
    _tool("HassLightSet", "Sets the brightness percentage or color of a light", _target({
        "brightness": {"type": "integer", "minimum": 0, "maximum": 100,
                       "description": "The brightness percentage of the light between 0 and 100"},
        "color": {"type": "string"},
        "temperature": {"type": "integer"},
    })),
    _tool("HassClimateSetTemperature", "Sets the target temperature of a climate device or "
          "entity", _target({"temperature": {"type": "number"}}, required=["temperature"])),
    _tool("HassSetPosition", "Sets the position of a device or entity",
          _target({"position": {"type": "integer", "minimum": 0, "maximum": 100}},
                  required=["position"])),
    _tool("HassMediaPause", "Pauses a media player", _target()),
    _tool("HassMediaUnpause", "Resumes a media player", _target()),
    _tool("HassMediaNext", "Skips a media player to the next item", _target()),
    _tool("HassSetVolume", "Sets the volume percentage of a media player", _target(
        {"volume_level": {"type": "integer", "minimum": 0, "maximum": 100}},
        required=["volume_level"])),
    _tool("HassStartTimer", "Starts a new timer", {"type": "object", "properties": {
        "hours": {"type": "integer", "minimum": 0},
        "minutes": {"type": "integer", "minimum": 0},
        "seconds": {"type": "integer", "minimum": 0},
        "name": {"type": "string"},
        "conversation_command": {"type": "string"},
    }}),
    _tool("HassCancelTimer", "Cancels a timer", {"type": "object", "properties": {
        "start_hours": {"type": "integer"}, "start_minutes": {"type": "integer"},
        "start_seconds": {"type": "integer"}, "name": {"type": "string"},
        "area": {"type": "string"},
    }}),
    _tool("HassListAddItem", "Add item to a todo list", {"type": "object", "properties": {
        "item": {"type": "string"}, "name": {"type": "string"},
    }, "required": ["item", "name"]}),
    _tool("GetLiveContext", "Provides real-time information about the CURRENT state, value, "
          "or mode of devices, sensors, entities, or areas. Use this tool for: 1. Answering "
          "questions about current conditions (e.g., 'Is the light on?'). 2. As the first step "
          "in conditional actions (e.g., 'If the weather is rainy, turn off sprinklers' "
          "requires checking the weather first).", {"type": "object", "properties": {}}),
    # Beispielskript mit Feldern (so exportiert HA ein freigegebenes Skript als Tool)
    _tool("szene_setzen", "Setzt eine Lichtszene in einem Raum. Felder: raum, szene, "
          "helligkeit.", {"type": "object", "properties": {
              "raum": {"type": "string", "description": "Raum, in dem die Szene gesetzt wird",
                       "enum": ["wohnzimmer", "kueche", "schlafzimmer", "arbeitszimmer"]},
              "szene": {"type": "string", "description": "Name der Szene",
                        "enum": ["film", "lesen", "essen", "aus"]},
              "helligkeit": {"type": "integer", "minimum": 1, "maximum": 100,
                             "description": "Helligkeit in Prozent (optional)"},
          }, "required": ["raum", "szene"]}),
]


# --------------------------------------------------------------------------
# Testfälle: (Befehl, Prüffunktion über alle Tool-Calls von Runde 1)
# --------------------------------------------------------------------------
def _s(v):
    if isinstance(v, list):
        return " ".join(_s(x) for x in v)
    return str(v or "").lower()


def _has(calls, tool, pred):
    return any(c["name"] == tool and pred(c["args"]) for c in calls)


CASES = [
    ("Mach das Licht in der Küche an",
     lambda c: _has(c, "HassTurnOn", lambda a: "küche" in _s(a.get("area")) or "küche" in _s(a.get("name")))),
    ("Schalte die Stehlampe aus",
     lambda c: _has(c, "HassTurnOff", lambda a: "stehlampe" in _s(a.get("name")))),
    ("Dimm das Deckenlicht im Wohnzimmer auf 30 Prozent",
     lambda c: _has(c, "HassLightSet", lambda a: a.get("brightness") == 30 and "deckenlicht" in _s(a.get("name")))),
    ("Stell die Heizung im Bad auf 22 Grad",
     lambda c: _has(c, "HassClimateSetTemperature", lambda a: float(a.get("temperature", 0)) == 22
                    and ("bad" in _s(a.get("name")) or "bad" in _s(a.get("area"))))),
    ("Fahr das Rollo im Schlafzimmer halb runter",
     lambda c: _has(c, "HassSetPosition", lambda a: a.get("position") == 50
                    and "schlafzimmer" in _s(a.get("name")) + _s(a.get("area")))),
    ("Mach Filmabend im Wohnzimmer mit 20 Prozent Helligkeit",
     lambda c: _has(c, "szene_setzen", lambda a: a.get("raum") == "wohnzimmer" and a.get("szene") == "film"
                    and a.get("helligkeit") == 20)),
    ("Ich will im Arbeitszimmer lesen, mach mal passendes Licht",
     lambda c: _has(c, "szene_setzen", lambda a: a.get("raum") == "arbeitszimmer" and a.get("szene") == "lesen")),
    ("Ist die Haustür abgeschlossen?",
     lambda c: _has(c, "GetLiveContext", lambda a: True)),
    ("Stell einen Timer auf 10 Minuten",
     lambda c: _has(c, "HassStartTimer", lambda a: a.get("minutes") == 10)),
    ("Mach im Erdgeschoss alle Lichter aus",
     lambda c: _has(c, "HassTurnOff", lambda a: "erdgeschoss" in _s(a.get("floor"))
                    and ("light" in _s(a.get("domain")) or not a.get("name")))),
]


def fake_tool_result(name, args):
    """Antwort im Format, das HA an das LLM zurückgibt."""
    if name == "GetLiveContext":
        return {"success": True, "result": live_context()}
    if name == "szene_setzen":
        return {"success": True, "result": {}}
    target = args.get("name") or args.get("area") or args.get("floor") or "Gerät"
    return {"speech": {}, "response_type": "action_done",
            "data": {"targets": [], "success": [{"name": target, "type": "entity", "id": "x"}],
                     "failed": []}}


# --------------------------------------------------------------------------
# HTTP + Drosselung
# --------------------------------------------------------------------------
class Throttle:
    """Hält sich unter RPM/TPM, damit kein 429 die Latenz verfälscht."""

    def __init__(self, rpm, tpm):
        self.rpm, self.tpm = rpm, tpm
        self.log = collections.deque()  # (zeit, tokens)

    def wait(self, need_tokens):
        waited = 0.0
        while True:
            now = time.time()
            while self.log and now - self.log[0][0] > 60:
                self.log.popleft()
            used = sum(t for _, t in self.log)
            if len(self.log) < self.rpm and used + need_tokens <= self.tpm:
                return waited
            pause = max(0.5, 60 - (now - self.log[0][0]) + 0.2) if self.log else 0.5
            time.sleep(pause)
            waited += pause

    def note(self, tokens):
        self.log.append((time.time(), tokens))


def http(method, url, key, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
        "User-Agent": "ha-llm-bench/1.0"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read())
            headers = dict(r.headers)
        return time.perf_counter() - t0, 200, payload, headers
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read())
        except Exception:
            payload = {"error": str(e)}
        return time.perf_counter() - t0, e.code, payload, dict(e.headers)


def chat(cfg, key, messages, throttle, est_tokens):
    base = GROQ_URL if cfg["provider"] == "groq" else GEMINI_URL
    body = {"model": cfg["model"], "messages": messages, "tools": TOOLS,
            "tool_choice": "auto", "temperature": 0.2, "max_tokens": 1024}
    if cfg.get("reasoning_effort"):
        body["reasoning_effort"] = cfg["reasoning_effort"]
    for attempt in range(6):
        throttle.wait(est_tokens)
        dt, code, resp, headers = http("POST", f"{base}/chat/completions", key, body)
        if code == 200:
            usage = resp.get("usage") or {}
            throttle.note(usage.get("total_tokens", est_tokens))
            return dt, resp, headers
        throttle.note(est_tokens)
        err = json.dumps(resp)[:300]
        if code == 400 and "reasoning" in err and "reasoning_effort" in body:
            print(f"    ! reasoning_effort nicht akzeptiert, ohne weiter: {err}", file=sys.stderr)
            body.pop("reasoning_effort")
            cfg["reasoning_effort"] = None
            continue
        if code == 429 or code >= 500:
            pause = float(headers.get("retry-after") or headers.get("Retry-After") or 10)
            print(f"    ! HTTP {code}, warte {pause:.0f}s: {err[:150]}", file=sys.stderr)
            time.sleep(min(pause, 90))
            continue
        raise RuntimeError(f"HTTP {code}: {err}")
    raise RuntimeError("zu viele Wiederholungen")


def echo_assistant(msg):
    """Assistant-Nachricht für Runde 2 zurückschicken (Gemini braucht extra_content/Signaturen)."""
    out = {"role": "assistant", "content": msg.get("content")}
    if msg.get("tool_calls"):
        out["tool_calls"] = msg["tool_calls"]
    return out


def run_case(cfg, key, text, check, throttle, est):
    msgs = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": text}]
    dt1, r1, h1 = chat(cfg, key, msgs, throttle, est)
    m1 = r1["choices"][0]["message"]
    calls = []
    for tc in m1.get("tool_calls") or []:
        try:
            args = json.loads(tc["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {"_unparsable": tc["function"].get("arguments")}
        calls.append({"id": tc.get("id"), "name": tc["function"]["name"], "args": args})
    try:
        ok = bool(check(calls))
    except Exception:
        ok = False
    u1 = r1.get("usage") or {}
    res = {"text": text, "ok": ok, "calls": [{"name": c["name"], "args": c["args"]} for c in calls],
           "t1": dt1, "tok1": u1.get("total_tokens"), "prompt1": u1.get("prompt_tokens"),
           "server1": u1.get("total_time"), "t2": None, "tok2": None, "answer": m1.get("content"),
           "ratelimit": {k: v for k, v in h1.items() if k.lower().startswith("x-ratelimit")}}
    if calls:
        msgs.append(echo_assistant(m1))
        for c in calls:
            msgs.append({"role": "tool", "tool_call_id": c["id"], "name": c["name"],
                         "content": json.dumps(fake_tool_result(c["name"], c["args"]), ensure_ascii=False)})
        dt2, r2, _ = chat(cfg, key, msgs, throttle, est + 300)
        m2 = r2["choices"][0]["message"]
        u2 = r2.get("usage") or {}
        res.update(t2=dt2, tok2=u2.get("total_tokens"), server2=u2.get("total_time"),
                   answer=m2.get("content"), extra_calls=len(m2.get("tool_calls") or []))
    return res


# --------------------------------------------------------------------------
def list_models(keys):
    for prov, base in (("groq", GROQ_URL), ("gemini", GEMINI_URL)):
        if not keys.get(prov):
            print(f"{prov}: kein Schlüssel")
            continue
        _, code, resp, _ = http("GET", f"{base}/models", keys[prov])
        ids = sorted(m.get("id", "") for m in resp.get("data", [])) if code == 200 else resp
        print(f"{prov}: {ids}")


def pct(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    k = (len(vals) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def summarize(name, cfg, results):
    t1 = [r["t1"] for r in results]
    tt = [r["t1"] + (r["t2"] or 0) for r in results]
    tok = [(r["tok1"] or 0) + (r["tok2"] or 0) for r in results]
    reqs = [1 + (1 if r["t2"] is not None else 0) for r in results]
    ok = sum(r["ok"] for r in results)
    s = {"model": name, "n": len(results), "ok": ok,
         "t1_med": pct(t1, .5), "t1_p90": pct(t1, .9),
         "total_med": pct(tt, .5), "total_p90": pct(tt, .9),
         "tokens_per_cmd": statistics.mean(tok) if tok else None,
         "prompt_tokens": statistics.mean(r["prompt1"] or 0 for r in results)}
    lim = cfg.get("limits")
    if lim and s["tokens_per_cmd"]:
        rq = statistics.mean(reqs)
        s["cmds_per_min"] = min(lim["rpm"] / rq, lim["tpm"] / s["tokens_per_cmd"])
        s["cmds_per_day"] = min(lim["rpd"] / rq, lim["tpd"] / s["tokens_per_cmd"])
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--cases", default="")
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--list-models", action="store_true")
    a = ap.parse_args()

    keys = load_keys()
    if a.list_models:
        list_models(keys)
        return
    cases = CASES if not a.cases else [CASES[int(i) - 1] for i in a.cases.split(",")]
    print(f"System-Prompt: {len(system_prompt())} Zeichen, {len(TOOLS)} Tools, "
          f"{len(cases)} Befehle x {a.runs} Durchläufe\n")

    all_results, summaries = {}, []
    for name in a.models.split(","):
        cfg = dict(MODELS[name])
        key = keys.get(cfg["provider"])
        if not key:
            print(f"== {name}: kein Schlüssel, übersprungen\n")
            continue
        throttle = Throttle(cfg["rpm_budget"], cfg["tpm_budget"])
        print(f"== {name} ({cfg['model']})")
        res, est = [], 2500
        try:
            for run in range(a.runs):
                for text, check in cases:
                    r = run_case(cfg, key, text, check, throttle, est)
                    est = (r["prompt1"] or est) + 200
                    res.append(r)
                    calls = "; ".join(f"{c['name']}({json.dumps(c['args'], ensure_ascii=False)})"
                                      for c in r["calls"]) or "-"
                    t2 = f"{r['t2']:.2f}s" if r["t2"] is not None else "  -  "
                    print(f"  {'OK ' if r['ok'] else 'XX '} R1 {r['t1']:.2f}s  R2 {t2}  "
                          f"{(r['tok1'] or 0) + (r['tok2'] or 0):>5} tok  {text!r}\n"
                          f"       -> {calls}\n       => {(r['answer'] or '').strip()[:120]!r}")
        except Exception as e:  # Modell abbrechen, die anderen weiter messen
            print(f"  !! Abbruch: {e}")
        all_results[name] = res
        if res:
            summaries.append(summarize(name, cfg, res))
            if res[-1]["ratelimit"]:
                print(f"  Rate-Limit-Header: {res[-1]['ratelimit']}")
        print()

    def f(v, fmt):
        return format(v, fmt) if v is not None else "-"

    print(f"{'Modell':<14}{'OK':>7}{'R1 med':>8}{'R1 p90':>8}{'ges med':>9}{'ges p90':>9}"
          f"{'Prompt':>8}{'Tok/Bef':>9}{'Bef/min':>9}{'Bef/Tag':>9}")
    for s in summaries:
        print(f"{s['model']:<14}{s['ok']:>3}/{s['n']:<3}{f(s['t1_med'], '.2f'):>8}"
              f"{f(s['t1_p90'], '.2f'):>8}{f(s['total_med'], '.2f'):>9}{f(s['total_p90'], '.2f'):>9}"
              f"{f(s['prompt_tokens'], '.0f'):>8}{f(s['tokens_per_cmd'], '.0f'):>9}"
              f"{f(s.get('cmds_per_min'), '.1f'):>9}{f(s.get('cmds_per_day'), '.0f'):>9}")
    with open(a.out, "w") as fh:
        json.dump({"summaries": summaries, "results": all_results}, fh, ensure_ascii=False, indent=1)
    print(f"\nDetails: {a.out}")


if __name__ == "__main__":
    main()
