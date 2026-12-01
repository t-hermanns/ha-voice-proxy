"""Smoke-Test gegen einen laufenden Router mit echtem HA-Prompt (2 Runden wie HA, Ollama-Format).
Aufruf auf dem Pi: python3 smoke_test.py http://127.0.0.1:11444 [Befehl]
Braucht ~/llm-bench/ha_prompt.py + bench.py (für Prompt und Tools).
"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.expanduser("~/llm-bench"))
import ha_prompt  # noqa: E402

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:11444"
TEXT = sys.argv[2] if len(sys.argv) > 2 else "Mach die Stehlampe aus"


def chat(messages):
    body = json.dumps({"model": "router:latest", "messages": messages, "tools": ha_prompt.TOOLS,
                       "stream": True}).encode()
    req = urllib.request.Request(URL + "/api/chat", data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    msg = {"role": "assistant", "content": "", "tool_calls": []}
    with urllib.request.urlopen(req, timeout=60) as r:
        for line in r:
            part = json.loads(line)
            msg["content"] += part["message"].get("content") or ""
            msg["tool_calls"] += part["message"].get("tool_calls") or []
    return msg, time.perf_counter() - t0


msgs = [{"role": "system", "content": ha_prompt.system_prompt()}, {"role": "user", "content": TEXT}]
m1, t1 = chat(msgs)
print(f"Runde 1 {t1:.2f}s: {json.dumps(m1['tool_calls'], ensure_ascii=False)} {m1['content']!r}")
if m1["tool_calls"]:
    msgs.append(m1)
    for tc in m1["tool_calls"]:
        res = {"result": "Live Context: Stehlampe ist an"} if "LiveContext" in tc["function"]["name"] \
            else {"speech": {}, "response_type": "action_done",
                  "data": {"success": [{"name": "Stehlampe", "type": "entity", "id": "light.stehlampe"}], "failed": []}}
        msgs.append({"role": "tool", "content": json.dumps({"data": res, "error": False})})
    m2, t2 = chat(msgs)
    print(f"Runde 2 {t2:.2f}s: {m2['content']!r}  (gesamt {t1 + t2:.2f}s)")
with urllib.request.urlopen(URL + "/status") as r:
    st = json.load(r)
print("Status last:", json.dumps(st["last"], ensure_ascii=False))
