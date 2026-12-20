#!/usr/bin/env python3
"""Console A/B benchmark for the garlic-llm OpenAI-compatible API (stdlib only).

Sends one request to POST /v1/chat/completions, measures it from the response, prints a
compact table, and (with --json) appends the result so later runs can be compared. This is
the phase-2 tool: baseline "1 72" vs "1 72 noflush" in /data/garlic_attn.txt, same prompt,
same console, decode tok/s is the number that moves.

Everything below is verified against the source (branch coding-ready):

  Endpoints (chat/api.c:420,447,470)
    GET  /health              no key needed; {"status":"ok","busy":..,"waiting":..}
    GET  /v1/models           data[].id, data[].context_length, data[].loaded (dual package)
    POST /v1/chat/completions the only completions endpoint; there is NO /v1/completions
    (any other path gets 404, chat/api.c:474-477).

  Request fields (chat/api_proto.c:795-892, api_chat_parse)
    messages      required, non-empty array of {role, content}        (:815-827)
    temperature   0..2, default 0.7 when absent                       (:829-836)
    max_completion_tokens OR max_tokens, 1..32768; counts the ANSWER only,
                  reasoning is separate                               (:837-845, api_run.inc:11-16)
    stream        true/false (bool)                                   (:846-853)
    stream_options.include_usage  true -> one extra chunk with usage before [DONE]
                                                                          (:854-856, api_run.inc:977-983)
    model         string; any unknown name is answered by the loaded model (:864-869)
    seed          integer, makes sampling repeatable                  (:870-874)
    think: chat_template_kwargs.enable_thinking, then top-level enable_thinking,
           then top-level think (all bool); also reasoning_effort     (:876-890)
           OR the text switch: the last user message ending in /think or /no_think
           (api_proto.c:429-447, read at api_run.inc:285). --nothink sends BOTH
           chat_template_kwargs.enable_thinking=false and enable_thinking=false.
    n != 1 is refused; logprobs & friends ignored.

  Response / usage fields (chat/api_proto.c:584-600,610-641,643-673,690-701)
    usage.prompt_tokens                              (counts tools and the whole prompt)
    usage.completion_tokens                          (answer + reasoning tokens)
    usage.total_tokens
    usage.prompt_tokens_details.cached_tokens        (prompt tokens reused from a saved prefix)
    usage.completion_tokens_details.reasoning_tokens (only present when reasoning happened)
    finish_reason: "stop" | "length" | "tool_calls"  (api_run.inc:807,854,948)
    stream chunks: choices[0].delta.content / .reasoning_content / .role; the first chunk
    carries only delta.role (api_run.inc:794), the last one only finish_reason (:974),
    then the usage chunk (choices: []) and "data: [DONE]" (:984).
    Non-stream: one JSON object, choices[0].message.content / .reasoning_content.

  Prompt-reading silence (chat/api_run.inc:757,787-790,997-1015)
    The prompt is read BEFORE anything is sent: with stream:true the SSE headers go out
    only after the whole prompt is read, so TTFT measured here includes prefill (a base
    PS4 reads ~62 tok/s of prompt: 30K ~= 8 min, 60K ~= 23 min, README.md:150). With
    stream:false nothing arrives until the reply is complete, so "TTFT" = total time.
    The first chunk (delta.role) marks prefill done; the first content/reasoning delta is
    the first generated token.

  Errors (chat/api.c:126-157,372-377; api_run.inc:606-636)
    503 code "busy" + Retry-After: 5  (queue of 8 full)   -> retried here
    503 code "model_loading" + Retry-After (dual package) -> retried here
    400 code "context_length_exceeded" / "invalid_body"   -> printed, exit 1
    Authorization: Bearer <key> when a key is set         (chat/api.c:266-273)

Prompt sizing: --prompt-tokens N builds a prompt of roughly N tokens by repeating a fixed
list of short common words (~1 token each, plus one question to make the model answer). It
is an approximation: the exact count is usage.prompt_tokens in the reply. --prompt-file
sends the file's text instead (keep it under the 1 MiB body limit, chat/api.c:398-403).

Usage examples (phase-2 A/B, see docs/opencode-setup.md):
  python pc/bench_api.py --url http://192.168.1.5:8080/v1 --prompt-tokens 30000 \
      --max-tokens 256 --repeat 3 --label "1 72" --json bench.json
  # write "1 72 noflush" to /data/garlic_attn.txt, restart the app, run again with
  # --label "1 72 noflush" --json bench.json  -> the script compares decode tok/s.
"""

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

# Short common words, ~1 token each in Qwen's BPE (approximation only; usage.prompt_tokens
# is the truth). Repeated cyclically to size the prompt.
WORDS = (
    "the of and to in a is that it for as with was on be at by i this from or have not but "
    "what all were when one you said an each which she do their if will up other about out "
    "many then them these so some would into has more her two like him see time could make than "
    "came no first over way work well where after back long most call found through when give "
    "much own under never each just now small large every young hard little point right think "
    "before life hands place case week years day night world house water room mother light story "
    "answer word name book door tree rain wind fire stone road field mountain river island city "
    "friend child people hand eye face head heart mind body foot voice sound silence color shape "
    "line circle square number letter page chapter question problem reason thought memory dream "
    "morning evening summer winter spring autumn season clock hour minute moment second hour "
).split()

QUESTION = "\n\nSummarize the passage above in a few sentences."


def fail(msg, code=1):
    print("bench: %s" % msg, file=sys.stderr)
    sys.exit(code)


def normalize_url(url):
    """Base URL -> (models_url, chat_url). Accepts with or without a trailing /v1."""
    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    return base + "/v1/models", base + "/v1/chat/completions"


def http_json(url, method="GET", body=None, key=None, timeout=30, retries=30):
    """One request with 503/Retry-After handling (the queue and model_loading).
    Returns (parsed JSON, seconds spent waiting on Retry-After), so callers keep the waits out of their timings."""
    headers = {"Accept": "application/json"}
    if body is not None:
        headers["Content-Type"] = "application/json"
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body).encode("utf-8") if body is not None else None
    waited = 0.0
    for attempt in range(1, retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8")), waited
        except urllib.error.HTTPError as e:
            if e.code == 503:
                wait = e.headers.get("Retry-After") or "5"
                try:
                    wait = max(1.0, min(float(wait), 300.0))
                except ValueError:
                    wait = 5.0
                try:
                    detail = json.loads(e.read().decode("utf-8", "replace")).get("error", {})
                except Exception:
                    detail = {}
                print("bench: 503 %s (Retry-After %s s), attempt %d/%d -- waiting %.0f s"
                      % (detail.get("code") or "busy", wait, attempt, retries, wait))
                time.sleep(wait)
                waited += wait
                continue
            # any other HTTP error: show the server's message and stop
            try:
                err = json.loads(e.read().decode("utf-8", "replace")).get("error", {})
                msg = "%s (code %s)" % (err.get("message") or e.reason, err.get("code") or "?")
            except Exception:
                msg = str(e)
            fail("HTTP %d from %s: %s" % (e.code, url, msg), 1)
        except urllib.error.URLError as e:
            fail("cannot reach %s: %s\n  (is the API on -- L3 on the chat screen -- and the "
                 "address right? see Settings -> Network -> View Connection Status)" % (url, e.reason), 2)
        except TimeoutError:
            fail("timed out after %g s against %s (raise --timeout)" % (timeout, url), 2)
        except OSError as e:
            # the connection died mid-request (the app restarted, the socket was reset): a message, not a traceback
            fail("connection error from %s: %s" % (url, e), 2)
    fail("gave up after %d retries (503) against %s" % (retries, url), 1)


def query_model(base, key, timeout):
    """GET /v1/models; the loaded model's id (dual package: loaded:true), else the single one."""
    models_url, _ = normalize_url(base)
    obj, _ = http_json(models_url, key=key, timeout=timeout)
    data = obj.get("data") or []
    if not data:
        fail("%s returned no models" % models_url, 1)
    for m in data:
        if m.get("loaded"):
            return m.get("id") or ""
    return data[0].get("id") or ""


def build_prompt(args):
    """(text, approx_tokens). --prompt-file wins; else a repeated word list sized to --prompt-tokens."""
    if args.prompt_file:
        try:
            with open(args.prompt_file, "r", encoding="utf-8") as f:
                text = f.read()
        except OSError as e:
            fail("cannot read --prompt-file %s: %s" % (args.prompt_file, e), 1)
        # rough estimate: ~4 characters per token for ordinary text
        return text, max(1, len(text) // 4)
    n_words = max(1, args.prompt_tokens)
    parts = [WORDS[i % len(WORDS)] for i in range(n_words)]
    text = " ".join(parts) + QUESTION
    return text, n_words + 8   # + the question, roughly


def usage_numbers(obj):
    """(prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens, finish_reason)."""
    u = obj.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    cdetails = u.get("completion_tokens_details") or {}
    finish = None
    choices = obj.get("choices") or []
    if choices:
        finish = choices[0].get("finish_reason")
    return (u.get("prompt_tokens"), details.get("cached_tokens"), u.get("completion_tokens"),
            cdetails.get("reasoning_tokens"), finish)


def run_stream(chat_url, body, key, timeout, state, retries=30):
    """One streamed request. Fills `state` (dict) live as data arrives, so a Ctrl-C mid-stream
    reports what had arrived; retries 503 (the queue is full, the model is loading) with
    Retry-After, exactly like http_json does -- streaming is the default mode, so it needs the
    retry too. Returns the result dict."""
    headers = {"Accept": "text/event-stream", "Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(chat_url, data=data, headers=headers, method="POST")
    first_chunk = None      # prefill done (delta.role chunk goes out right after the prompt is read)
    first_token = None      # first content/reasoning delta
    content_chunks = 0
    usage = None
    finish = None
    # live progress: main()'s KeyboardInterrupt report reads these, so they must be set while the
    # stream runs, not only after it ends (a stale run's numbers would be reported otherwise).
    # partial flips to True only once the stream has started, so an interrupt during the prefill
    # wait or a 503 Retry-After sleep reports nothing misleading.
    state.update({"partial": False, "first_token": None, "chunks": 0, "usage": None,
                  "finish": None, "elapsed": 0.0})
    attempt = 0
    while True:
        attempt += 1
        t0 = time.monotonic()   # (per attempt: a 503 wait is not part of TTFT or decode time)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                state["partial"] = True
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    now = time.monotonic()
                    if obj.get("usage"):
                        usage = obj["usage"]
                        state["usage"] = usage
                    if obj.get("error"):
                        fail("error inside the stream: %s" % obj["error"].get("message"), 1)
                    for ch in obj.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("role") and first_chunk is None:
                            first_chunk = now   # (the role chunk: everything before it was prefill silence)
                        piece = delta.get("content") or delta.get("reasoning_content") or ""
                        if piece:
                            if first_token is None:
                                first_token = now
                            content_chunks += 1
                            state["chunks"] = content_chunks
                            state["first_token"] = first_token
                        if ch.get("finish_reason"):
                            finish = ch["finish_reason"]
                            state["finish"] = finish
                    state["elapsed"] = time.monotonic() - t0
                break   # the stream ended (with [DONE], or the connection closed)
        except urllib.error.HTTPError as e:
            if e.code == 503:
                if attempt >= retries:
                    fail("503 busy survived the retry loop (unexpected)", 1)
                wait = e.headers.get("Retry-After") or "5"
                try:
                    wait = max(1.0, min(float(wait), 300.0))
                except ValueError:
                    wait = 5.0
                try:
                    detail = json.loads(e.read().decode("utf-8", "replace")).get("error", {})
                except Exception:
                    detail = {}
                print("bench: 503 %s (Retry-After %s s), attempt %d/%d -- waiting %.0f s"
                      % (detail.get("code") or "busy", wait, attempt, retries, wait))
                time.sleep(wait)
                continue
            # any other HTTP error: show the server's message and stop
            try:
                err = json.loads(e.read().decode("utf-8", "replace")).get("error", {})
                msg = "%s (code %s)" % (err.get("message") or e.reason, err.get("code") or "?")
            except Exception:
                msg = str(e)
            fail("HTTP %d from %s: %s" % (e.code, chat_url, msg), 1)
        except urllib.error.URLError as e:
            fail("cannot reach %s: %s" % (chat_url, e.reason), 2)
        except TimeoutError:
            fail("timed out after %g s against %s (raise --timeout)" % (timeout, chat_url), 2)
        except OSError as e:
            # the connection died mid-request (the app restarted, the socket was reset): a message, not a traceback
            fail("connection error from %s: %s" % (chat_url, e), 2)
    state["partial"] = False

    total = time.monotonic() - t0
    ttft = (first_token - t0) if first_token else None
    # decode tok/s: all completion tokens over the time from the first token to the end of the
    # stream (the first token is included; the same formula every run, which is what the A/B
    # compares -- the off-by-one token cancels between the two sides)
    gen = None
    if usage and usage.get("completion_tokens") is not None:
        gen = usage["completion_tokens"]           # answer + reasoning (exact)
    elif content_chunks:
        gen = content_chunks                       # approximation: one chunk ~= one token
    decode = None
    if gen is not None and first_token and total > (first_token - t0):
        decode = gen / (total - (first_token - t0))
    prompt_tokens = cached = completion = reasoning = None
    if usage:
        prompt_tokens = usage.get("prompt_tokens")
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        completion = usage.get("completion_tokens")
        reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    return {
        "stream": True,
        "ttft_s": ttft,
        "prefill_s": (first_chunk - t0) if first_chunk else None,
        "decode_tok_s": decode,
        "gen_tokens": gen,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "finish": finish,
        "total_s": total,
    }


def run_whole(chat_url, body, key, timeout):
    """One non-streamed request: a single JSON reply after the whole prefill + generation."""
    t0 = time.monotonic()
    obj, waited = http_json(chat_url, method="POST", body=body, key=key, timeout=timeout)
    total = time.monotonic() - t0 - waited   # (the 503 Retry-After waits are not the server's time)
    prompt_tokens, cached, completion, reasoning, finish = usage_numbers(obj)
    return {
        "stream": False,
        # nothing is sent until the reply is whole (api_run.inc:997-1015): no TTFT to measure
        "ttft_s": total,
        "prefill_s": None,
        # every token finished by the time the reply arrived; the server-side rate is not visible
        "decode_tok_s": None,
        "gen_tokens": completion,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached,
        "completion_tokens": completion,
        "reasoning_tokens": reasoning,
        "finish": finish,
        "total_s": total,
    }


def print_row(label, r, prompt_approx):
    def f(v, fmt="%.1f"):
        return (fmt % v) if isinstance(v, (int, float)) else "-"
    print("%-20s %8s %9s %12s %10s %8s %6s"
          % (label[:20], f(prompt_approx, "%d"), f(r["ttft_s"]), f(r["decode_tok_s"]),
             f(r["cached_tokens"], "%d") if r["cached_tokens"] is not None else "-",
             f(r["total_s"]), (r["finish"] or "?")[:6]))


HEADER = "%-20s %8s %9s %12s %10s %8s %6s"
COLS = ("label", "prompt~", "TTFT s", "decode t/s", "cached", "total s", "fin")


def print_header():
    print(HEADER % COLS)
    print("-" * len(HEADER % COLS))


def compare(json_path, result, label, skip=0):
    """Print decode tok/s deltas against the runs already in the --json file. skip: how many
    records this invocation appended (the file's last ones) -- dropped, so the current run is
    not compared against itself."""
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            old = [json.loads(line) for line in f if line.strip()]
    except (OSError, ValueError):
        return
    old = old[:-skip] if skip else old
    old = [o for o in old if o.get("decode_tok_s")]
    if not old:
        return
    cur = result["decode_tok_s"]
    print("compare (decode tok/s delta vs previous runs):")
    for o in old[-10:]:
        if cur:
            print("  %-24s %6.1f  (%+.1f)" % (o.get("label", "?")[:24], o["decode_tok_s"],
                                              cur - o["decode_tok_s"]))
        else:
            print("  %-24s %6.1f  (this run: whole reply, no decode rate)" % (o.get("label", "?")[:24],
                                                                              o["decode_tok_s"]))


def main():
    ap = argparse.ArgumentParser(description="A/B benchmark for the garlic-llm console API "
                                             "(see the header of this file for the verified schema)")
    ap.add_argument("--url", default="http://192.168.1.x:8080/v1",
                    help="base URL, with or without /v1 (default: %(default)s)")
    ap.add_argument("--key", default=None, help="API key (Authorization: Bearer), if the console has one")
    ap.add_argument("--model", default=None,
                    help="model name; default: the id from GET /v1/models (loaded one in the dual package)")
    ap.add_argument("--prompt-tokens", type=int, default=1024,
                    help="approximate prompt size in tokens, built from a repeated word list "
                         "(approximation: usage.prompt_tokens is exact)")
    ap.add_argument("--prompt-file", default=None,
                    help="send this file's text as the prompt instead of --prompt-tokens")
    ap.add_argument("--max-tokens", type=int, default=256,
                    help="max_tokens: the answer only, reasoning is separate (1..32768)")
    ap.add_argument("--repeat", type=int, default=1, help="how many times to run each measurement")
    ap.add_argument("--stream", dest="stream", action="store_true", default=True,
                    help="streamed request (default): TTFT and decode tok/s are measurable")
    ap.add_argument("--no-stream", dest="stream", action="store_false",
                    help="one whole JSON reply: no TTFT/decode split, usage is still exact")
    ap.add_argument("--label", default="run", help="tags the run for comparisons")
    ap.add_argument("--json", dest="json_out", default=None, metavar="OUT.json",
                    help="append each result as one JSON line to OUT.json; compares with earlier runs")
    ap.add_argument("--nothink", action="store_true",
                    help="disable reasoning for this request (chat_template_kwargs.enable_thinking "
                         "false + enable_thinking false; the text switch is /no_think)")
    ap.add_argument("--seed", type=int, default=None, help="seed for repeatable sampling (optional)")
    ap.add_argument("--timeout", type=float, default=1800.0,
                    help="socket timeout in seconds (default 1800: a 60K-token prefill takes ~23 min)")
    args = ap.parse_args()

    if args.prompt_tokens < 1 and not args.prompt_file:
        fail("--prompt-tokens must be >= 1", 1)
    if not 1 <= args.max_tokens <= 32768:
        fail("--max-tokens must be 1..32768", 1)
    if args.repeat < 1:
        fail("--repeat must be >= 1", 1)

    models_url, chat_url = normalize_url(args.url)
    model = args.model or query_model(args.url, args.key, args.timeout)
    prompt, prompt_approx = build_prompt(args)

    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "stream": args.stream,
    }
    if args.seed is not None:
        body["seed"] = args.seed
    if args.nothink:
        body["chat_template_kwargs"] = {"enable_thinking": False}
        body["enable_thinking"] = False
    if args.stream:
        body["stream_options"] = {"include_usage": True}   # usage chunk before [DONE]

    print("bench: %s | model %s | prompt ~%d tokens (%s) | max_tokens %d | %s%s"
          % (args.label, model, prompt_approx,
             args.prompt_file or "word list", args.max_tokens,
             "stream" if args.stream else "whole reply", " | nothink" if args.nothink else ""))
    print_header()

    results = []
    state = {}
    try:
        for i in range(args.repeat):
            if args.repeat > 1:
                print("  run %d/%d ..." % (i + 1, args.repeat))
            if args.stream:
                r = run_stream(chat_url, body, args.key, args.timeout, state)
            else:
                r = run_whole(chat_url, body, args.key, args.timeout)
            r["label"] = args.label
            results.append(r)
            print_row(args.label, r, r["prompt_tokens"] if r["prompt_tokens"] else prompt_approx)
            if args.json_out:
                with open(args.json_out, "a", encoding="utf-8") as f:
                    rec = dict(r)
                    rec["time"] = time.strftime("%Y-%m-%dT%H:%M:%S")
                    rec["prompt_tokens_approx"] = prompt_approx
                    f.write(json.dumps(rec) + "\n")
    except KeyboardInterrupt:
        print("\nbench: interrupted.", file=sys.stderr)
        if state.get("partial"):
            el = state.get("elapsed")
            print("bench: partial run: %d content chunks, %s elapsed%s"
                  % (state.get("chunks") or 0, ("%.1f s" % el) if el else "?",
                     "" if state.get("usage") else ", no usage yet"), file=sys.stderr)
        # keep and print whatever completed
        if results:
            print("bench: %d completed run(s) above." % len(results), file=sys.stderr)
        else:
            sys.exit(130)

    if len(results) > 1:
        good = [r for r in results if r["decode_tok_s"]]
        if good:
            avg = sum(r["decode_tok_s"] for r in good) / len(good)
            print("%-20s %8s %9s %12s %10s %8s %6s"
                  % (("avg of %d" % len(results))[:20], "-", "-", "%.1f" % avg, "-", "-", "-"))
    if args.json_out:
        last = results[-1] if results else None
        if last:
            compare(args.json_out, last, args.label, skip=len(results))
        else:
            compare(args.json_out, {"decode_tok_s": None}, args.label)


if __name__ == "__main__":
    main()
