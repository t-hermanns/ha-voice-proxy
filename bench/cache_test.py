#!/usr/bin/env python3
"""Prüft Groq-Prompt-Caching im Free Tier.

Variante B (wie mit Router): System-Prompt + Tools identisch, Uhrzeit in der User-Nachricht.
Variante A (wie HA):         Uhrzeit (sekundengenau) am Ende des System-Prompts.
Je 3 Anfragen, ausgegeben werden usage (cached_tokens) und die Rate-Limit-Header.
Aufruf: python3 cache_test.py openai/gpt-oss-120b
"""
import json
import sys
import time
from datetime import datetime

import bench

MODEL = sys.argv[1] if len(sys.argv) > 1 else "openai/gpt-oss-120b"
COMMAND = "Schalte die Stehlampe aus"


def base_prompt():
    # bench.system_prompt() ohne die Uhrzeit-Zeile
    return "\n".join(l for l in bench.system_prompt().split("\n") if not l.startswith("Current time"))


def now_line():
    n = datetime.now()
    return f"Current time is {n:%H:%M:%S}. Today's date is {n:%Y-%m-%d}."


def messages(variant):
    if variant == "A":
        return [{"role": "system", "content": base_prompt() + "\n" + now_line()},
                {"role": "user", "content": COMMAND}]
    return [{"role": "system", "content": base_prompt()},
            {"role": "user", "content": f"{COMMAND}\n({now_line()})"}]


def main():
    key = bench.load_keys()["groq"]
    for variant in ("B", "A"):
        print(f"--- Variante {variant} ({'Uhrzeit in User-Nachricht' if variant == 'B' else 'Uhrzeit im System-Prompt'})")
        for i in range(3):
            body = {"model": MODEL, "messages": messages(variant), "tools": bench.TOOLS,
                    "tool_choice": "auto", "temperature": 0.2, "max_tokens": 512,
                    "reasoning_effort": "low"}
            dt, code, resp, h = bench.http("POST", f"{bench.GROQ_URL}/chat/completions", key, body)
            rl = {k.replace("x-ratelimit-", ""): v for k, v in h.items()
                  if k.lower().startswith("x-ratelimit") and "tokens" in k.lower()}
            if code != 200:
                print(f"  #{i + 1} HTTP {code} {json.dumps(resp)[:200]} retry-after={h.get('retry-after')} {rl}")
                time.sleep(float(h.get("retry-after") or 10))
                continue
            u = resp.get("usage") or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
            print(f"  #{i + 1} {dt:.2f}s prompt={u.get('prompt_tokens')} cached={cached} "
                  f"completion={u.get('completion_tokens')} total={u.get('total_tokens')}  {rl}")
            if i == 0 and variant == "B":
                print(f"     usage komplett: {json.dumps(u)}")
            time.sleep(2)


if __name__ == "__main__":
    main()
