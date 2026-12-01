"""Lokaler Test des Routers mit Fake-Groq/Gemini und dem echten ollama-Client (wie HA).

    python -m venv .venv && .venv/bin/pip install aiohttp ollama==0.6.2
    python test_router.py
Verbraucht kein echtes Kontingent.
"""
import asyncio
import json
import os
import sys
import tempfile

FAKE = 18001
os.environ.update(GROQ_URL=f"http://127.0.0.1:{FAKE}/groq", GEMINI_URL=f"http://127.0.0.1:{FAKE}/gemini",
                  GEMINI_API_KEY="fake", GROQ_TIMEOUT="1", LISTEN_PORT="18002",
                  STATE_FILE=os.path.join(tempfile.mkdtemp(), "usage.json"),
                  LAST_REQUEST_FILE=os.path.join(tempfile.mkdtemp(), "last_request.json"))
keyfile = os.path.join(tempfile.mkdtemp(), "groq_key")
open(keyfile, "w").write("fake\n")
os.environ["GROQ_KEY_FILE"] = keyfile

from aiohttp import web  # noqa: E402
import ollama  # noqa: E402
import router as R  # noqa: E402

LOG = []          # (provider, model, body)
BEHAVIOR = {}     # model -> "ok" | "429" | "slow" | "500"


def reply(model, body, provider):
    msgs = body["messages"]
    if msgs[-1]["role"] == "tool":
        msg = {"role": "assistant", "content": f"Erledigt ({model})."}
    else:
        tc = {"id": "x1", "type": "function",
              "function": {"name": "intent__HassTurnOff", "arguments": json.dumps({"name": "Stehlampe"})}}
        if provider == "gemini":
            tc["extra_content"] = {"google": {"thought_signature": "SIG-123"}}
        msg = {"role": "assistant", "content": None, "tool_calls": [tc]}
    return {"choices": [{"message": msg}], "usage": {"prompt_tokens": 1500, "completion_tokens": 50,
                                                     "total_tokens": 1550}}


async def fake(request):
    provider = request.match_info["provider"]
    body = await request.json()
    LOG.append((provider, body["model"], body))
    beh = BEHAVIOR.get(body["model"], "ok")
    if beh == "429":
        return web.json_response({"error": {"message": "Rate limit reached ... tokens per minute (TPM)"}},
                                 status=429, headers={"retry-after": "7"})
    if beh == "slow":
        await asyncio.sleep(2)
    if beh == "strdomain":
        tc = {"id": "x1", "type": "function", "function": {
            "name": "intent__HassTurnOn", "arguments": json.dumps({"area": "Arbeitszimmer", "domain": "light"})}}
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": "Licht an",
                                                           "tool_calls": [tc]}}],
                                  "usage": {"prompt_tokens": 1500, "completion_tokens": 50, "total_tokens": 1550}})
    if beh == "500":
        return web.json_response({"error": "overloaded"}, status=503)
    if beh == "empty":   # nur Denktext / Müll, kein Tool-Aufruf
        return web.json_response({"choices": [{"message": {"role": "assistant", "content": "**"}}],
                                  "usage": {"prompt_tokens": 1500, "completion_tokens": 5, "total_tokens": 1505}})
    return web.json_response(reply(body["model"], body, provider), headers={
        "x-ratelimit-remaining-tokens": "6000", "x-ratelimit-reset-tokens": "7.5s"})


async def ha_turn(client, text):
    """Ablauf wie HA: Runde 1, Tool ausführen, Runde 2."""
    msgs = [{"role": "system", "content": "Du bist ein Sprachassistent."},
            {"role": "user", "content": text}]
    tools = [{"type": "function", "function": {"name": "intent__HassTurnOff", "parameters": {
        "type": "object", "properties": {"name": {"type": "string"}}}}}]
    for _ in range(3):
        stream = await client.chat(model="router:latest", messages=list(msgs), tools=tools, stream=True)
        content, calls = "", []
        async for part in stream:
            content += part["message"].get("content") or ""
            calls += part["message"].get("tool_calls") or []
        if not calls:
            return content
        msgs.append(ollama.Message(role="assistant", content=content,
                                   tool_calls=[ollama.Message.ToolCall(function=c["function"]) for c in calls]))
        for c in calls:
            assert c["function"]["arguments"] == {"name": "Stehlampe"}, c
            msgs.append(ollama.Message(role="tool", content=json.dumps({"data": {"success": True}, "error": False})))
    raise AssertionError("zu viele Runden")


def models_used():
    return [m for _, m, _ in LOG]


async def main():
    fake_app = web.Application()
    fake_app.router.add_post("/{provider}/chat/completions", fake)
    r1 = web.AppRunner(fake_app)
    await r1.setup()
    await web.TCPSite(r1, "127.0.0.1", FAKE).start()
    app = R.make_app()
    r2 = web.AppRunner(app)
    await r2.setup()
    await web.TCPSite(r2, "127.0.0.1", 18002).start()
    client = ollama.AsyncClient(host="http://127.0.0.1:18002")
    rt = app["router"]
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        print(f"{'OK  ' if cond else 'FAIL'} {name} {info}")
        ok &= bool(cond)

    tags = await client.list()
    check("list() zeigt router:latest", tags.models[0].model == "router:latest")

    # 1) Normalfall: beide Runden bei 120b, tool_call_id passt
    LOG.clear()
    ans = await ha_turn(client, "Schalte die Stehlampe aus")
    check("Normalfall 120b beide Runden", models_used() == ["openai/gpt-oss-120b"] * 2, models_used())
    r2body = LOG[1][2]["messages"]
    check("tool_call_id verknüpft", r2body[-1]["tool_call_id"] == r2body[-2]["tool_calls"][0]["id"])
    check("Antwort kommt an", ans.startswith("Erledigt"), ans)

    # 2) 120b liefert 429 -> 20b; danach wird 120b übersprungen
    LOG.clear()
    BEHAVIOR["openai/gpt-oss-120b"] = "429"
    await ha_turn(client, "aus")
    check("429 -> Fallback 20b", models_used() == ["openai/gpt-oss-120b", "openai/gpt-oss-20b",
                                                   "openai/gpt-oss-20b"], models_used())
    BEHAVIOR.clear()
    LOG.clear()
    await ha_turn(client, "aus")
    check("120b bleibt gesperrt (retry-after)", models_used() == ["openai/gpt-oss-20b"] * 2, models_used())
    rt.backends[0].blocked_until = 0

    # 3) Groq zu langsam / kaputt -> Gemini, Signatur wird in Runde 2 wieder eingesetzt
    LOG.clear()
    BEHAVIOR.update({"openai/gpt-oss-120b": "slow", "openai/gpt-oss-20b": "500"})
    await ha_turn(client, "aus")
    check("Timeout+503 -> Gemini, Runde 2 überspringt gesperrte Groq-Modelle",
          models_used() == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"] + ["gemini-3.1-flash-lite"] * 2, models_used())
    g2 = [b for p, m, b in LOG if p == "gemini"][-1]["messages"]
    sig = g2[-2]["tool_calls"][0].get("extra_content", {}).get("google", {}).get("thought_signature")
    check("Gemini-Signatur wieder eingesetzt", sig == "SIG-123", sig)
    check("Gemini reasoning_effort minimal", LOG[-1][2].get("reasoning_effort") == "minimal")

    # 4) Sticky: Runde 1 von Gemini, Groq wieder frei -> Runde 2 trotzdem Gemini
    BEHAVIOR.clear()
    LOG.clear()
    rt.backends[0].blocked_until = rt.backends[1].blocked_until = 0
    BEHAVIOR.update({"openai/gpt-oss-120b": "500", "openai/gpt-oss-20b": "500"})
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "aus 2"}]
    first = await client.chat(model="router:latest", messages=msgs, stream=False)
    BEHAVIOR.clear()
    rt.backends[0].blocked_until = rt.backends[1].blocked_until = 0   # Sperre abgelaufen
    msgs += [first.message, {"role": "tool", "content": "{}"}]
    await client.chat(model="router:latest", messages=msgs, stream=False)
    check("Runde 2 nach Gemini wieder beim schnellsten Modell", models_used()[-1] == "openai/gpt-oss-120b",
          models_used())

    # 5) Minutenkontingent: eigener Zähler voll -> 120b übersprungen
    LOG.clear()
    import time
    rt.backends[0].minute_log = [(time.time(), 7900)]
    await ha_turn(client, "aus")
    check("TPM voll -> 20b", models_used()[0] == "openai/gpt-oss-20b", models_used())
    rt.backends[0].minute_log = []

    # 6) alles kaputt -> sauberer Fehler, den der ollama-Client als ResponseError meldet
    BEHAVIOR.update({m: "500" for m in ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "gemini-3.1-flash-lite"]})
    try:
        await ha_turn(client, "aus")
        check("Totalausfall -> Fehler", False)
    except ollama.ResponseError as err:
        check("Totalausfall -> ResponseError", True, str(err)[:90])
    BEHAVIOR.clear()

    for x in rt.backends: x.blocked_until = 0
    # 7) Lokal ausgeführter Befehl im Verlauf ('HassTurnOff' ohne Präfix) -> wird umbenannt
    LOG.clear()
    tools = [{"type": "function", "function": {"name": "intent__HassTurnOff", "parameters": {"type": "object"}}}]
    hist = [{"role": "system", "content": "s"}, {"role": "user", "content": "mach die Stehlampe aus"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "HassTurnOff",
                                                                              "arguments": {"name": "Stehlampe"}}}]},
            {"role": "tool", "content": "{}"}, {"role": "assistant", "content": "Ausgeschaltet"},
            {"role": "user", "content": "mach die wieder an"}]
    await client.chat(model="router:latest", messages=hist, tools=tools, stream=False)
    sent = LOG[-1][2]["messages"]
    check("Alte Tool-Runde als Textnotiz", [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
          and "tool_calls" not in sent[2] and sent[2]["content"].startswith("Ausgeschaltet\n[ausgeführt: HassTurnOff(name=Stehlampe)"),
          sent[2].get("content"))
    ha_res = json.dumps({"data": {"speech": {"plain": {"speech": "Licht ausgeschaltet"}}, "response_type": "action_done",
                                  "data": {"success": [{"name": "Arbeitszimmer"}, {"name": "Decke"}], "failed": []}}, "error": False})
    check("HA-Ergebnis kurz zusammengefasst", R.summarize_result(ha_res) == "Erfolg: Arbeitszimmer, Decke; Licht ausgeschaltet",
          R.summarize_result(ha_res))
    long_res = json.dumps({"data": {"result": "x" * 2000}, "error": False})
    check("Langes Ergebnis gekürzt", len(R.summarize_result(long_res)) <= R.NOTE_RESULT_CHARS + 1)
    check("Notiz-Nachahmung aus Antwort entfernt", R.clean_answer("Läuft.\n[ausgeführt: x(y=1)]") == "Läuft.")
    check("Geschützter Bindestrich ersetzt", R.clean_answer("Stehlampe‑Licht") == "Stehlampe-Licht")
    check("Kurzer Tool-Name wird angeglichen", R.Router.fix_tool_name("HassTurnOff", {"intent__HassTurnOff"})
          == "intent__HassTurnOff")
    check("Letzte Anfrage gespeichert", json.load(open(os.environ["LAST_REQUEST_FILE"], encoding="utf-8"))
          ["messages"][-1]["content"] == "mach die wieder an")

    # 8) domain als Text: Verlauf wird zur Liste, Groq bekommt gelockertes Schema, HA bekommt Liste
    LOG.clear()
    BEHAVIOR["openai/gpt-oss-120b"] = "strdomain"
    tp = {"type": "object", "properties": {"area": {"type": "string"},
                                           "domain": {"type": "array", "items": {"type": "string"}}}}
    tools = [{"type": "function", "function": {"name": n, "parameters": tp}}
             for n in ("intent__HassTurnOn", "intent__HassTurnOff")]
    hist = [{"role": "system", "content": "s"}, {"role": "user", "content": "Licht Arbeitszimmer aus"},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {
                "name": "HassTurnOff", "arguments": {"area": "Arbeitszimmer", "domain": "light"}}}]},
            {"role": "tool", "content": "{}"}, {"role": "assistant", "content": "Licht ausgeschaltet"},
            {"role": "user", "content": "mach das wieder an"}]
    r = await client.chat(model="router:latest", messages=hist, tools=tools, stream=False)
    body = LOG[-1][2]
    check("domain-Text wird zur Liste", R.normalize_args({"domain": "light"}, {"domain": {"type": "array"}})
          == {"domain": ["light"]})
    check("Groq-Schema gelockert", "anyOf" in body["tools"][0]["function"]["parameters"]["properties"]["domain"])
    got = r.message.tool_calls[0].function.arguments
    check("HA bekommt domain als Liste", got.get("domain") == ["light"], got)
    check("Leerzeichen bereinigt", " " not in (r.message.content or ""), repr(r.message.content))
    BEHAVIOR.clear()

    # 8b) Auswahlfeld konto (enum) wie in einem HA-Skript mit Feldern
    kp = {"titel": {"type": "string"}, "konto": {"type": "string", "enum": ["Alex", "Sam"],
                                                  "description": "Wessen Konto."}}
    check("konto 'Sams' -> Sam", R.normalize_args({"titel": "x", "konto": "Sams"}, kp)
          == {"titel": "x", "konto": "Sam"})
    check("konto leer -> weggelassen", R.normalize_args({"titel": "x", "konto": ""}, kp) == {"titel": "x"})
    check("konto unbekannt -> weggelassen", R.normalize_args({"konto": "Oma"}, kp) == {})
    rk = R.relax_tools([{"type": "function", "function": {"name": "script__musik_abspielen",
                                                          "parameters": {"type": "object", "properties": kp}}}])
    kprop = rk[0]["function"]["parameters"]["properties"]["konto"]
    check("Groq-Schema: enum als Text", "enum" not in kprop and "Alex, Sam" in kprop["description"], kprop)

    # 8c) null in optionalen Feldern (Groq-400 '/titel: expected string, but got null')
    check("null-Feld weggelassen", R.normalize_args({"titel": "Jazz", "konto": None}, kp) == {"titel": "Jazz"})
    rq = R.relax_tools([{"type": "function", "function": {"name": "t", "parameters": {
        "type": "object", "required": ["a"], "properties": {"a": {"type": "string"}, "b": {"type": "string",
                                                                                         "description": "B"}}}}}])
    pr = rq[0]["function"]["parameters"]["properties"]
    check("Groq-Schema: optional erlaubt null, Pflichtfeld nicht",
          pr["a"] == {"type": "string"} and {"type": "null"} in pr["b"]["anyOf"] and pr["b"]["description"] == "B", pr)

    # 8d) leere Antwort ohne Tool-Aufruf -> nächstes Modell
    for x in rt.backends:
        x.blocked_until = 0
        x.minute_log = []
    LOG.clear()
    BEHAVIOR["openai/gpt-oss-120b"] = "empty"
    r = await client.chat(model="router:latest", messages=[{"role": "system", "content": "s"},
                                                           {"role": "user", "content": "spiel nochmal"}],
                          stream=False)
    check("Leere Antwort -> 20b", models_used() == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
          and bool(r.message.tool_calls), models_used())
    BEHAVIOR.clear()

    # 9) Status-Endpunkt
    import aiohttp
    async with aiohttp.ClientSession() as s:
        st = await (await s.get("http://127.0.0.1:18002/status")).json()
    check("/status liefert Zähler", st["requests"] > 0 and len(st["backends"]) == 3)
    print(json.dumps(st["backends"][0], ensure_ascii=False))
    await r2.cleanup()
    await r1.cleanup()
    sys.exit(0 if ok else 1)


asyncio.run(main())
