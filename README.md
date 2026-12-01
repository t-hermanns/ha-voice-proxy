# ha-voice-proxy

A voice assistant backend for [Home Assistant](https://www.home-assistant.io/) Assist. It is built to answer fast and to run on free API tiers. Two small Python services run on a Raspberry Pi:

- **`stt/`**: a speech-to-text proxy that speaks Home Assistant's Wyoming protocol.
- **`llm/`**: an LLM router that looks like an Ollama server to Home Assistant and forwards each request to the fastest provider with quota left.

```
microphone ─► HA Assist ─► stt-proxy (Wyoming, :10300)
                              ├─ voice activity detection (nothing leaves the Pi until speech is heard)
                              ├─ Google Cloud Speech-to-Text  (free 60 min/month, budgeted)
                              └─ Gemini audio transcription   (fallback when the budget is used up)
                   HA Assist ─► llm-router (Ollama API, :11434)
                              ├─ Groq gpt-oss-120b ─┐
                              ├─ Groq gpt-oss-20b  ─┼─ first backend with quota left wins
                              └─ Gemini flash-lite ─┘
                              └─ tool calls back to HA (lights, scripts, …)
                   HA Assist ─► TTS (Google Cloud TTS via the HA integration) ─► speaker
```

## Goal

Fast voice control on a Raspberry Pi using only free API tiers. A spoken command with a tool call (for example *"turn off the lights downstairs"*) takes about **1 s median for the LLM part**.

## stt-proxy

- **Budgeted Google STT.** Google Speech-to-Text V1 bills every request rounded up to 15 s and gives 60 free minutes a month. The proxy reserves the worst-case cost *before* each request, caps the audio it sends, and books the actually billed time afterwards. The billing month uses Pacific time, as Google's does.
- **Gemini fallback.** If a request would exceed the monthly limit, the audio is transcribed by Gemini instead.
- **Voice activity detection.** WebRTC VAD on 30 ms frames, combined with a sliding 300 ms window, a minimum of 150 ms of speech and an RMS floor. The threshold was calibrated on recordings: room noise peaked at 232, quiet speech stayed above 400, and the floor is set at 350. Silent recordings are never sent anywhere.
- A `/status` endpoint shows the budget and request counters. An optional debug mode keeps the last recordings locally for tuning.

## llm-router

- **Ollama-compatible API** (`/api/chat`, `/api/tags`, `/api/show`, …), so Home Assistant's stock Ollama integration can use it with no custom component.
- **Format translation** between Ollama chat and OpenAI `chat/completions`, including tool calls and tool results.
- **Fallback chain with quota awareness.** Groq models whose per-minute or per-day token and request limits would be exceeded are skipped *before* the call, based on response headers and a persisted 24 h counter, instead of failing with a 429. Models that time out or return 5xx are put on a cooldown.
- **Consistent turns.** Round 2 of a command (tool result → spoken answer) goes to the same model as round 1.
- **Tool-call repair.** Models sometimes return shortened tool names, single values where HA expects arrays, or enum values that don't quite match. The router fixes these before HA sees them. For Groq, strict enum schemas are relaxed so that it doesn't reject the call.
- **Gemini thought signatures** are cached and re-inserted, because HA does not send them back.
- **Compact history.** The tool rounds of earlier commands are condensed into short notes to keep prompts small.

## Benchmark

The model order is not a guess. `bench/bench.py` (standard library only) rebuilds the HA Assist prompt for a made-up home (16 entities, 14 tools including a script with enum fields) and runs 10 test commands against each candidate model. It measures round 1 (command → tool call) and the full turn (plus the spoken answer), and it checks each tool call against an expected result: the right intent, entity, area and values.

| Model | Correct | Round 1 median | Full turn median | Full turn p90 |
|---|---|---|---|---|
| Groq gpt-oss-120b | 9/10 | 0.56 s | 1.00 s | 1.35 s |
| Groq gpt-oss-20b | 8/10 | 0.43 s | 0.84 s | 1.03 s |
| Qwen 3.8 27B | 8/10 | 0.62 s | 1.01 s | 2.03 s |
| Gemini flash-lite | 9/10 | 1.12 s | 3.44 s | 18.28 s |

gpt-oss-120b gives the best mix of accuracy and latency, so it leads the chain. Gemini is the last fallback because of its long tail. These times cover the LLM part only, not STT or TTS. Each model ran once over the 10 commands, so read this as a sample, not a definitive benchmark. Raw results are in `bench/results/`.

`bench/cache_test.py` checks whether Groq's free tier caches the prompt. It compares two layouts: the current time at the end of the system prompt, as HA sends it, and the time moved into the user message. The router counts cached tokens separately, so they don't use up the daily token budget.

```bash
cd bench
GEMINI_API_KEY=... python3 bench.py --runs 1 --out results/res.json   # Groq key read from ../secrets/groq_key
```

## Tests

`llm/test_router.py` runs the router against fake Groq and Gemini backends, using the real `ollama` Python client, the same one HA uses. It covers format translation, tool-call repair, quota skipping, fallback and cooldowns, and uses no real quota:

```bash
cd llm
python -m venv .venv && .venv/bin/pip install aiohttp ollama==0.6.2
python test_router.py
```

`llm/smoke_test.py` sends one real request through a running router.

## Running it

1. Put the credentials into `./secrets/` and set `GEMINI_API_KEY`; see `.env.example`.
2. Build and start:
   ```bash
   docker build -t voice-proxy-stt:local stt
   docker build -t voice-proxy-llm:local llm
   docker compose up -d
   ```
3. In Home Assistant:
   - add a **Wyoming** integration pointing at `127.0.0.1:10300` (STT);
   - add an **Ollama** integration pointing at `http://127.0.0.1:11434` with model `router:latest` (conversation agent);
   - pick both, plus a TTS engine, in an Assist pipeline.

Both containers use host networking but bind to `127.0.0.1` only, with memory limits of 160 MB (STT) and 96 MB (router).

Configuration is done through environment variables. The defaults and their meaning are at the top of `stt/proxy.py` and `llm/router.py`. Code comments and log messages are in German.
