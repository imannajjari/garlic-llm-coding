# Using OpenCode (or any OpenAI client) against Garlic LLM on a PS4

This guide points a coding agent such as OpenCode at the Garlic LLM API on your console, for long-context agent work. Everything is verified against the source (Sources at the end); estimates are marked.

## 1. Connecting

Turn the API on: press **L3** on the chat screen (or *Settings → API and web
chat → Turn on when Garlic opens*). The screen shows the address, e.g.
`API · 192.168.1.5:8080`. Without a key configured, no authentication is
needed; with one (*Settings → API and web chat → Require a key*, or
`/data/garlic_api_key.txt`), send `Authorization: Bearer <key>`.

`GET /v1/models` reports the model name (`Qwen3.5-9B`, or
`Ternary Bonsai 2.5 27B` on the 27B / dual package) and its `context_length`.
Use exactly what it reports as the model name; any other name is answered by
the loaded model — except in the dual package, where naming the *other* model
restarts the app with it (`503`, code `model_loading`, with `Retry-After`).

Example OpenCode provider config (`opencode.json`):

```json
{ "provider": { "garlic": {
    "npm": "@ai-sdk/openai-compatible",
    "name": "Garlic (PS4)",
    "options": { "baseURL": "http://192.168.1.5:8080/v1", "headerTimeout": 2400000 },
    "models": { "Qwen3.5-9B": { "name": "Qwen3.5-9B (PS4)" } }
} } }
```

**Context size.** The 9B reads 65536 tokens with the console's second memory
block, 32768 without it (the 27B: 32768, or 8192 reduced without the block).
The coding build reads 65536 without the second block (PLAN.md phase 1b).
Always check `context_length` in `GET /v1/models` and size the client to it —
messages, tool schemas and the reply share the window. A request that does not
fit gets `400` with code `context_length_exceeded` and the numbers.

**Timeouts — the important one.** Prompt reading is *silent*: even with
`stream: true`, nothing is sent (not even headers) until the whole prompt has
been read. On a base PS4 the 9B reads 30K tokens in about 8 minutes and 60K in
about 23 (≈62 tokens/s prefill, estimated from those figures). Set client
request/read timeouts well above that (tens of minutes), or the client gives up
mid-prefill. The console's log shows each prompt's tokens, kept tokens and
seconds; the controller's ○ stops a long read or reply (the client gets what
was written, `finish_reason: "length"`).

**OpenCode's knobs — measured.** OpenCode gives a request `headerTimeout`
milliseconds to produce its first response header; the default is **300000 (5
min)**, a timed-out request is retried **up to three times**, and then the
session goes idle-failed. Because reading is silent, that default kills every
cold prefill over ≈20K tokens (5 min at ≈62–70 tok/s): measured 2026-12-21, a
~24K-token agent request (system + tools + file reads) died at exactly 300.08 s,
three attempts over — the console stayed busy ~20 min while `GET /health`
answered in 0.1 s throughout. The app never crashed; the client gave up.
`chunkTimeout` (default 900000 — 15 min between streamed chunks) never binds at
≈41 tok/s decode; leave `timeout` (whole request) unset. **40 min (`2400000`, in
the example above)** covers the worst cold read — the full 64K window from
scratch, ≈25–30 min on a PS4. Current V2-style configs spell the same knob
`settings.headerTimeout`.

**Answer sizing.** `max_tokens` counts the *answer only* — reasoning tokens do
not count toward it, and `usage.completion_tokens_details.reasoning_tokens`
reports them. Without `max_tokens` the answer may use the rest of the window
(reasoning starts only when at least 512 tokens are left for the answer).
Skip reasoning per request by ending the last user message with `/no_think`
(or `/think`), or send `"chat_template_kwargs": {"enable_thinking": false}`.
For agent work, `/no_think` saves tokens and minutes per turn; the console's
think setting (R3 / *Settings → Conversation*: 512, 1024 or 4096) is the
fallback when neither is given.

## 2. Caches the agent should rely on

1. **Prompt-snap cache (in memory).** After a reply, the model state at the
   last `assistant` turn is kept. The next request — a client resends the whole
   conversation — reads only what is new. *Dropped by anything else that runs
   the model*: console chat, dictation, voice mode, a Python program.
2. **Pin cache (in memory, 9B + second memory block).** The state at the end
   of the first system message (including tools) is kept separately, so a
   *different* conversation with the same instructions/tools does not re-read
   them. Instructions shorter than 256 tokens are not pinned. Dropped when
   anything writes before that position — console chat (which runs from the
   start) spoils it, like everything else in item 1.
3. **Disk conversation cache (9B).** After a reply, the snapshot and the
   attention cache go to `/data/garlic_conv*` files, so a conversation comes
   back in **seconds** after an app restart or after another conversation used
   the model in between (instead of minutes). Default: **2 slots**, 768 MiB
   total quota, conversations of at least 1024 tokens kept, 1024 MiB of disk
   reserved free; least recently used leaves first. Tune with
   `/data/garlic_conv.txt`: `"<slots> [quotaMiB] [minTokens] [reserveMiB]"`
   (slots 0–4, 0 disables; quota 64–4096; min 64–65536; reserve 0–4096).
   Files of another model or app version are removed automatically.

**Feedback:** `usage.prompt_tokens_details.cached_tokens` counts prompt tokens
reused from a saved prefix (0 = read from scratch). A healthy agent loop shows
most tokens cached; editing the conversation's beginning invalidates the caches.

## 3. Concurrency: one model, FIFO

The server runs **one request at a time**. Two simultaneous requests are both
answered, but the second waits its turn. A queue of up to **8 requests**
(8 MiB of bodies together; 2 MiB on the 27B) is accepted; beyond that you get
`503`, code `busy`, with `Retry-After: 5`. There is no true parallelism.
`GET /health` (no key needed) says `{"status":"ok","busy":...,"waiting":...}`
if a client wants to route elsewhere when busy.

For **two agents on one console**: have them alternate turns on conversations
that share the same system prompt and tools (the pin cache serves both), and
keep `slots=2` (the default) so both conversations also survive on disk.

## 4. Speed knobs (files in `/data`, read at startup)

- `garlic_attn.txt` — long-context attention waves: `"0"` off, `"1 <waves>"`
  on with 8–4096 waves per dispatch; no file = on. The 9B's default is **72**
  (fastest in the console's sweep); other models 144 (doubled on PS4 Pro).
  The word `noflush` after the waves skips the manual flush + L2 acquire between
  the two dispatches — **measurement only**: chunk results may be stale, never
  leave it on for real use.
- `garlic_spec.txt` — speculative decoding: `"<kmax> <theta>"`. Defaults:
  kmax 2 (base) / 3 (Pro), theta 0.5. **kmax 0 disables** the MTP head's
  drafting (slower). This is the main generation-speed lever: up to 41 tokens/s
  (49 on code) on a base PS4, up to 60 on a Pro.
- `garlic_think.txt` — reasoning cap as a single integer, 64–4096, overriding
  the Settings value. `/no_think` still wins per request.
- `garlic_kv.txt` — attention-cache bits `"4,4"`, `"3,3"` or `"2,3"` instead
  of `model.idx`'s (smaller cache, quality trade-off).
- `garlic_fast.txt` — integer mask of kernel shortcuts (default: all on; `0`
  = baseline kernels, for comparisons).
- `garlic_ctx.txt` — a single integer capping the context (test aid, e.g.
  `16384`).
- `garlic_convtest.txt` (`"<tokens>"`, default 2048) and `garlic_kvtest.txt`
  (`1` runs, `2..9` variants) — startup self-tests of the disk cache and the
  long-context cache. Test aids; leave them away in normal use.

**The coding build** — `python build_chat.py --coding` — is the slim 9B made
for API use: no dictation, no voice, no Python. It frees the dictation's
weights (~339 MiB) and the 376 MiB GPU tail the full app keeps for voice, and
gives both to the model and the KV cache so the 64K context fits where the
regular build would fall back to a smaller one; the MTP head (speculative
decoding) is kept. Its voice/dictation buttons are inactive by design.

## 5. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| First request takes many minutes | Cold caches: prefill runs at ≈62 tok/s (estimated) — 30K ≈ 8 min, 60K ≈ 23 min. Later turns read only new tokens (check `cached_tokens`). |
| Client times out with no data | Prompt reading sends nothing until it finishes, even streamed. Raise the client's header timeout above the prefill time — OpenCode: `headerTimeout` (§1; the 5 min default covers ≈20K cold tokens). |
| `503` code `busy` | Queue full (8 requests / 8 MiB of bodies). Retry after `Retry-After`. |
| `400` code `context_length_exceeded` | Client sized above `context_length` from `/v1/models`. Remember tool schemas count toward the window. |
| `413` | Request body over 1 MiB. Trim history/tools. |
| Replies slow / reasoning eats the budget | Think mode on: end messages with `/no_think` or send `enable_thinking: false`; cap with `garlic_think.txt`. |
| `503` code `model_loading` (dual package) | The app is restarting with the other model; retry after the `Retry-After`. |
| Voice/dictation buttons do nothing | Coding build (`--coding`): by design. |
| Caches cold after console use | Chat/dictation/voice/Python on the console drop the in-memory caches; the disk cache still helps (item 2.3). |

## 6. Benchmarking (pc/bench_api.py)

`pc/bench_api.py` (stdlib only) is the A/B tool for kernel changes: one request, a compact
table (label, prompt tokens, TTFT, decode tok/s, `cached_tokens`, total, finish), and
`--json` appends every run as one line so later runs are compared by decode tok/s delta.
TTFT **includes prefill**: nothing is sent until the prompt is read (even streamed), so for
a 30K prompt it is minutes; decode tok/s is `usage.completion_tokens` over the time after
the first token (exact, from the usage chunk; `--no-stream` has no decode split). 503
`busy`/`model_loading` are retried per `Retry-After` in both modes (streaming included, and
the retry waits never pollute TTFT or the decode rate); `--timeout` defaults to 1800 s.

Phase 2, baseline vs a change to `/data/garlic_attn.txt` (same prompt both times, so the
context length — and thus the decode rate — is comparable; `cached_tokens` shows whether a
run reused the saved prefix):

```bash
# 1) "1 72" in /data/garlic_attn.txt, app restarted, then:
python pc/bench_api.py --url http://192.168.1.5:8080/v1 --prompt-tokens 30000 \
    --max-tokens 256 --repeat 3 --nothink --label "1 72" --json bench.json
# 2) "1 72 noflush" written, app restarted, same command with --label "1 72 noflush":
python pc/bench_api.py --url http://192.168.1.5:8080/v1 --prompt-tokens 30000 \
    --max-tokens 256 --repeat 3 --nothink --label "1 72 noflush" --json bench.json
```

The second run prints the delta against the first. `--prompt-tokens` is an approximation
(repeated word list); `usage.prompt_tokens` is exact. `--prompt-file` sends a fixed text.

### Local dry-run (no console)

`pc/mock_api_server.py` (stdlib only) serves the same wire format on 127.0.0.1:18081 — SSE bytes
matching `chat/api_run.inc`/`api_proto.c`, the usage chunk with `choices:[]`, cached_tokens on a
repeated prompt, 503 busy + `Retry-After`, in-stream error events — so the whole bench pipeline
(streaming, retries, `--json` comparison, Ctrl-C partials) can be exercised before a console
session:

```bash
# terminal 1:
python pc/mock_api_server.py --prefill-delay 0.2 --token-delay 0.01
# terminal 2:
python pc/bench_api.py --url http://127.0.0.1:18081/v1 --prompt-tokens 64 --max-tokens 64 \
    --repeat 2 --label mock --json bench.json
```

Mock options: `--busy N --retry-after S` (N×503 before it succeeds), `--key`, `--error-after N`
(cut the stream), `--no-default-think`. Its timings are fake (0.2 s prefill, 0.01 s/token): it
proves the client's code paths, not the PS4's speed.

## Sources

- API on/off, address, key, endpoints, speeds: `README.md:19,31,129,141-144,159`; `chat/api.c:24,420`
- Model names, `context_length` in `/v1/models`, dual-package switch: `chat/main.c:48,3134`; `chat/api.c:90-92,447-451`; `README.md:149`
- Context sizes, prefill times (30K ≈ 8 min, 60K ≈ 23 min), `API_IDS`: `README.md:142`; `chat/api_run.inc:53-56`
- OpenCode timeout knobs (`headerTimeout` default 300000 ms, `chunkTimeout` 900000 ms, whole-request `timeout` unset; retry ×3 then idle-failed): opencode.ai's config JSON schema (`ProviderConfig.options`; V2 `Config.Provider.Settings`); the 300.08 s ×3 failure measured 2026-12-21 against a live console (~24K-token request, `/health` ok throughout)
- Queue 8, 8 MiB body budget (2 MiB lean), `503 busy` + `Retry-After: 5`, `/health` busy/waiting: `chat/api.c:47-51,126-156,201-212,363-377`; `README.md:143`; 1 MiB body limit: `chat/api_proto.h:35`
- `max_tokens` counts the answer only, `/think` `/no_think`, `enable_thinking`, `reasoning_content`: `chat/api_run.inc:11-16,709-718`; `README.md:151`
- Snap cache and its invalidation: `chat/api_run.inc:25-30,529-566`; `chat/main.c:687,706,1653,2105,2282`
- Pin cache (second block, ≥256 tokens, dropped by earlier writes): `chat/api_run.inc:38-43,66,428-455`
- Disk cache defaults 2/768/1024/1024, `/data/garlic_conv.txt` format and ranges, slots max 4, LRU: `chat/api_run.inc:69-79,457-525`; `chat/main.c:2663-2681`; `chat/conv_disk.h:31`; `README.md:150`
- `cached_tokens` in usage: `README.md:155`; `chat/api_run.inc:978,1006`
- `garlic_attn.txt` (default 72 for 9B): `chat/engine_attn.inc:7-8,16-20,59-72`; `garlic_spec.txt` (`"<kmax> <theta>"`, kmax 0 = off): `chat/engine_spec.inc:201-217`; `garlic_think.txt` (64..4096): `chat/main.c:640-648`
- `garlic_kv.txt` / `garlic_fast.txt` / `garlic_ctx.txt` / `garlic_convtest.txt` / `garlic_kvtest.txt`: `chat/engine_index.inc:75`; `chat/engine_t27.inc:60`; `chat/engine_spec.inc:45,170-185`; `chat/main.c:3079-3087,2683-2703,1102-1110`
- Coding build (~339 MiB dictation weights freed, 376 MiB GPU tail to KV cache, MTP kept): `build_chat.py:5-8,80-93,110-111,120-122`; `chat/main.c:3073-3077`
- Bench script schema (endpoints `chat/api.c:420,447,470`; request fields `chat/api_proto.c:795-892`; usage `chat/api_proto.c:584-600`; prefill silence `chat/api_run.inc:757,787-790,997-1015`; 503+Retry-After `chat/api.c:126-157,372-377`): `pc/bench_api.py` header