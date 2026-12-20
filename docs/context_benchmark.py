"""Needle-in-a-haystack context benchmark for a running Garlic LLM API.

Examples:
  python docs/context_benchmark.py --tokens 16000
  python docs/context_benchmark.py --tokens 60000 --timeout 2400

The script sends one long conversation with three secret codes at 10%, 50%
and 90% depth, asks the model to repeat them, then asks a second question on
the same conversation to measure prefix-cache reuse. `/health` is polled in a
background thread. Nothing is written to the console.
"""

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request

FILL = ("The quick brown fox jumps over the lazy dog. "
        "Garlic LLM runs large language models on the PlayStation 4 GPU. "
        "The sky is blue and the weather is pleasant today. ")
CODES = ["ALFA-11", "BETA-22", "GAMMA-33"]
CHARS_PER_TOKEN = 4.46  # measured on this FILL in the 16K run (16,275 -> 13,725)
DEPTHS = [0.10, 0.50, 0.90]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.getenv("GARLIC_URL", "http://192.168.1.10:8080"))
    ap.add_argument("--tokens", type=int, default=16000)
    ap.add_argument("--timeout", type=int, default=1200, help="client timeout per request, seconds")
    ap.add_argument("--chars-per-token", type=float, default=CHARS_PER_TOKEN)
    ap.add_argument("--no-second", action="store_true")
    args = ap.parse_args()

    n = int(args.tokens * args.chars_per_token / len(FILL))
    parts = [FILL] * n
    positions = [int(d * n) for d in DEPTHS]
    for p, code in zip(positions, CODES):
        parts[p] = "SECRET CODE %s." % code + " " + FILL
    question = ("Question: What are the three secret codes? "
                "Reply with just the codes, comma-separated.")
    first = " ".join(parts) + "\n" + question

    health, stop = [], threading.Event()

    def poll():
        while not stop.is_set():
            try:
                with urllib.request.urlopen(args.url + "/health", timeout=10) as r:
                    health.append(json.load(r))
            except Exception as exc:
                health.append({"error": str(exc)})
            stop.wait(60)

    def post(messages, max_tokens):
        body = json.dumps({"messages": messages, "max_tokens": max_tokens,
                           "temperature": 0}).encode("utf-8")
        req = urllib.request.Request(args.url + "/v1/chat/completions", body,
                                     {"Content-Type": "application/json"})
        t = time.time()
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            return round(time.time() - t, 2), json.load(r)

    threading.Thread(target=poll, daemon=True).start()
    print("target≈%d tokens, chars=%d, blocks=%d, depths=%s" %
          (args.tokens, len(first), n, DEPTHS), flush=True)

    try:
        sec, reply = post([{"role": "user", "content": first}], 64)
        answer = reply["choices"][0]["message"]["content"]
        print("REQUEST 1: " + json.dumps({"sec": sec, "usage": reply.get("usage"),
              "answer": answer}, ensure_ascii=False), flush=True)
        print("NEEDLES FOUND: " + json.dumps({c: c in answer for c in CODES}), flush=True)

        if not args.no_second:
            messages = [
                {"role": "user", "content": first},
                {"role": "assistant", "content": answer},
                {"role": "user", "content": "Question: Which console runs this model? "
                                             "Reply with one word."},
            ]
            sec2, reply2 = post(messages, 8)
            print("REQUEST 2: " + json.dumps({"sec": sec2, "usage": reply2.get("usage"),
                  "answer": reply2["choices"][0]["message"]["content"]},
                  ensure_ascii=False), flush=True)

        with urllib.request.urlopen(args.url + "/health", timeout=10) as r:
            print("HEALTH: " + r.read().decode(), flush=True)
    except urllib.error.HTTPError as exc:
        print("HTTP ERROR %s: %s" % (exc.code, exc.read().decode()[:1000]), flush=True)
    except Exception as exc:
        print("FAILED after %s: %s" % (type(exc).__name__, exc), flush=True)
    finally:
        stop.set()
        busy = [h for h in health if h.get("busy")]
        print("HEALTH during: samples=%d busy_seen=%s max_waiting=%s" %
              (len(health), bool(busy),
               max([h.get("waiting", 0) for h in health] or [0])), flush=True)


if __name__ == "__main__":
    main()
