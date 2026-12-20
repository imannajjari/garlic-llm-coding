#!/usr/bin/env python3
"""Mock of the garlic-llm PS4 console API, to dry-run pc/bench_api.py off the console.

Stdlib only (http.server + threading). Listens on 127.0.0.1:18081 by default and serves the
same wire format as the real API, shaped after the C source (branch coding-ready):

  GET  /health                {"status":"ok","busy":..,"waiting":..}      (api_proto.c:602-608)
  GET  /v1/models             {"object":"list","data":[...]}               (api_proto.c:530-565)
  POST /v1/chat/completions   streamed SSE or one whole JSON reply
                              (api_run.inc:787-790,956-1018; api_proto.c:610-701)

The streaming bytes match the real writer exactly:
  - headers "HTTP/1.1 200 OK\\r\\nContent-Type: text/event-stream\\r\\nCache-Control: no-cache\\r\\n
     Access-Control-Allow-Origin: *\\r\\nConnection: close\\r\\n\\r\\n"           (api_run.inc:788-789)
  - every event "data: " + compact JSON + "\\n\\n"                            (api_run.inc:157-166)
  - order: a delta.role chunk first (api_run.inc:792-796), then delta.reasoning_content /
    delta.content chunks (one token per event), then a chunk with an empty delta carrying
    only finish_reason (api_run.inc:972-976), then the usage chunk with "choices":[] when
    stream_options.include_usage (api_run.inc:977-983, api_proto.c:690-701), and finally the
    exact 14 bytes "data: [DONE]\\n\\n"                                       (api_run.inc:984)
  - chunk keys in the order id, object, created, model, choices, and delta keys in the order
    role, reasoning_content, content (api_proto.c:643-673); usage keys in the order
    prompt_tokens, completion_tokens, total_tokens, prompt_tokens_details.cached_tokens,
    completion_tokens_details.reasoning_tokens (the last only when reasoning happened)
    (api_proto.c:584-600).

Errors are shaped like the real ones too (api.c:126-157,372-377,398-403,443-446,474-477;
api_proto.c:703-712): 503 busy with "Retry-After" (the first --busy N chat requests get it),
400 invalid_body with the real parser's messages (api_proto.c:795-892), 401 invalid_api_key
(--key), 404 with a null code, 413 request_too_large over 1 MiB (API_MAX_BODY, api_proto.h:35).

Simulated timing (--prefill-delay, --token-delay): the prompt "read" sleeps before the first
byte goes out (the real API reads the whole prompt before the SSE headers: api_run.inc:757,
787-790), and each generated token (one delta event per token, as the real API streams it)
sleeps --token-delay, so TTFT and decode tok/s are measurable.

The reply is fake text: --answer-tokens words (capped by max_tokens, which makes finish_reason
"length" instead of "stop"), preceded by --reasoning-tokens reasoning words when thinking is
on. Thinking follows the request exactly as the real parser does: the /think or /no_think text
switch at the end of the last user message wins, then chat_template_kwargs.enable_thinking,
then top-level enable_thinking, then top-level think, then reasoning_effort; otherwise the
mock's own default (--no-default-think to turn it off) (api_proto.c:429-447,876-890). Every
request is logged with the thinking fields it carried, so --nothink can be verified.

usage: prompt_tokens is --prompt-tokens or an estimate (len/4, the same rule bench_api.py
uses); cached_tokens is --cached-tokens, or with the default (-1, auto) the same prompt sent
again reports the whole prefix as cached (what the real console does with a repeated prompt:
api_run.inc:531-541). --error-after N sends an error event inside the stream after N content
events (an engine error mid-reply, api_run.inc:986-992), then closes without [DONE].

Not simulated: the dual package's model switch (503 model_loading + app restart), tool calls,
and the /v1/models/<id> endpoint (bench_api.py does not use them; the 503 retry path is the
same code for busy and model_loading).

Usage:
  python pc/mock_api_server.py                          # 127.0.0.1:18081, sane defaults
  python pc/mock_api_server.py --busy 2 --retry-after 1 # the first 2 chat requests get 503
  python pc/mock_api_server.py --key secret             # requests need Authorization: Bearer secret
  python pc/bench_api.py --url http://127.0.0.1:18081/v1 --prompt-tokens 64 --repeat 2
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_BODY = 1 << 20   # API_MAX_BODY (api_proto.h:35)

# Fake reply tokens (one per generated event). Two words carry non-ASCII bytes so the UTF-8
# pass-through of the real writer (sb_json_str, api_proto.c:57) is exercised too.
REASONING_WORDS = ("hmm ", "so ", "the ", "user ", "asks ", "about ", "garlic ", "on ",
                   "the ", "ps4 ", "let ", "see ", "now ", "then ", "write ", "it ",
                   "carefully ", "once ", "more ", "ok ", "that ", "covers ", "the ", "point ")
ANSWER_WORDS = ("the ", "passage ", "says ", "that ", "garlic ", "runs ", "on ", "a ",
                "console ", "and ", "answers ", "quickly ", "with ", "small ", "tokens ",
                "caf\u00e9 ", "na\u00efve ", "words ", "mixed ", "in ", "utf ", "8 ",
                "for ", "bytes ", "and ", "lines ", "of ", "text ", "it ", "is ", "plain ",
                "and ", "short ", "and ", "ends ", "here ", "now ", "the ", "end ", "of ",
                "the ", "answer ", "word ", "list ", "runs ", "out ", "and ", "repeats ",
                "from ", "the ", "top ", "again ", "once ", "more ", "time ", "or ", "two ")


def dumps(obj):
    """Compact JSON, key order = insertion order, like the C writers (no spaces after , or :)."""
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def usage_dict(prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens):
    """write_usage (api_proto.c:584-600): the reasoning details only when reasoning happened."""
    u = {"prompt_tokens": prompt_tokens,
         "completion_tokens": completion_tokens,
         "total_tokens": prompt_tokens + completion_tokens,
         "prompt_tokens_details": {"cached_tokens": cached_tokens}}
    if reasoning_tokens:
        u["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    return u


def think_switch(text):
    """The /think, /no_think, /nothink switch at the end of a user message (api_think_switch,
    api_proto.c:429-447): case-sensitive, a whole word, spaces before it allowed. 1, 0 or -1."""
    n = len(text)
    while n and text[n - 1] in " \t\n\r":
        n -= 1
    for word, on in (("/no_think", 0), ("/nothink", 0), ("/think", 1)):
        k = len(word)
        if n < k or text[n - k:n] != word:
            continue
        if n > k and text[n - k - 1] not in " \t\n\r":
            continue   # part of a longer word or path, not the switch
        return on
    return -1


def parse_chat(body):
    """Mirror of api_chat_parse (api_proto.c:795-892). Returns (cr, None) or (None, error message)
    with the real parser's own messages, so a wrong request gets the real 400 text."""
    if not body:
        return None, "The request has no body. Send the JSON with a Content-Length header."
    try:
        obj = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, "The body is not valid JSON."
    if not isinstance(obj, dict):
        return None, "The body must be a JSON object."
    messages = obj.get("messages")
    if not isinstance(messages, list) or not messages:
        return None, "'messages' must be a non-empty array."
    for m in messages:
        if not isinstance(m, dict):
            return None, "Each message must be an object with 'role' and 'content'."
    temp = obj.get("temperature")
    if temp is not None and (isinstance(temp, bool) or not isinstance(temp, (int, float))
                             or temp < 0 or temp > 2):
        return None, "'temperature' must be a number from 0 to 2."
    mt = obj.get("max_completion_tokens")
    if mt is None:
        mt = obj.get("max_tokens")
    if mt is not None and (isinstance(mt, bool) or not isinstance(mt, (int, float))
                           or mt < 1 or mt > 32768):
        return None, "'max_tokens' must be a number from 1 to 32768."
    stream = obj.get("stream")
    if stream is not None and not isinstance(stream, bool):
        return None, "'stream' must be true or false."
    n = obj.get("n")
    if isinstance(n, (int, float)) and not isinstance(n, bool) and n != 1:
        return None, "Only n = 1 is supported."
    so = obj.get("stream_options")
    include_usage = isinstance(so, dict) and so.get("include_usage") is True
    # the reasoning fields, in the real order (api_proto.c:876-890)
    kw = obj.get("chat_template_kwargs")
    et = kw.get("enable_thinking") if isinstance(kw, dict) else None
    if not isinstance(et, bool):
        et = obj.get("enable_thinking")
    if not isinstance(et, bool):
        et = obj.get("think")
    think = et if isinstance(et, bool) else None
    effort = obj.get("reasoning_effort")
    if think is None and isinstance(effort, str):
        think = effort not in ("none", "minimal")

    def fld(v):
        return "true" if v is True else ("false" if v is False else "-")

    cr = {"messages": messages,
          "max_tokens": int(mt) if isinstance(mt, (int, float)) and not isinstance(mt, bool) else None,
          "stream": bool(stream) if stream is not None else False,
          "include_usage": include_usage,
          "think": think,
          "think_fields": "chat_template_kwargs.enable_thinking=%s enable_thinking=%s think=%s "
                          "reasoning_effort=%s"
                          % (fld(kw.get("enable_thinking") if isinstance(kw, dict) else None),
                             fld(obj.get("enable_thinking")), fld(obj.get("think")),
                             effort if isinstance(effort, str) else "-")}
    return cr, None


class State:
    def __init__(self, opts):
        self.opts = opts
        self.lock = threading.Lock()
        self.busy_left = opts.busy   # 503 busy replies left to serve
        self.chat_served = 0         # chat completions answered with 200
        self.last_prompt = None      # for the auto cached_tokens
        self.count = 0               # reply id counter

    def log(self, line):
        print("[mock %s] %s" % (time.strftime("%H:%M:%S"), line), flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "garlic-mock"
    sys_version = ""

    def log_message(self, fmt, *args):
        pass   # the mock logs in its own format (State.log)

    # ---- low-level reply helpers (the real API's header style: api.c:126-157) ----------------

    def _send(self, status, headers, body=b""):
        head = "HTTP/1.1 %s\r\n" % status
        for k, v in headers:
            head += "%s: %s\r\n" % (k, v)
        head += "\r\n"
        self.wfile.write(head.encode("ascii"))
        if body:
            self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True

    def _json_error(self, status, message, type_, code, extra_headers=()):
        """{"error":{"message":..,"type":..,"code":..}} (api_json_error, api_proto.c:703-712);
        header order Content-Type, Content-Length, extras, CORS, Connection (api.c:134-137)."""
        body = dumps({"error": {"message": message, "type": type_, "code": code}})
        headers = [("Content-Type", "application/json"),
                   ("Content-Length", str(len(body)))]
        headers.extend(extra_headers)
        headers.append(("Access-Control-Allow-Origin", "*"))
        headers.append(("Connection", "close"))
        self._send(status, headers, body)

    def _authorized(self):
        key = self.server.state.opts.key
        if not key:
            return True
        return self.headers.get("Authorization", "") == "Bearer " + key

    # ---- chunk / event writers (byte-exact after the C ones) ----------------------------------

    def _event(self, payload):
        """api_send_event (api_run.inc:157-166): "data: " + json + "\\n\\n"."""
        self.wfile.write(b"data: " + payload + b"\n\n")
        self.wfile.flush()

    def _chunk(self, rid, model, created, delta, finish):
        """api_json_chunk (api_proto.c:643-673): finish_reason always present (null or a string)."""
        return dumps({"id": rid, "object": "chat.completion.chunk", "created": created,
                      "model": model,
                      "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})

    def _usage_chunk(self, rid, model, created, usage):
        """api_json_chunk_usage (api_proto.c:690-701): choices:[] and the usage of the whole reply."""
        return dumps({"id": rid, "object": "chat.completion.chunk", "created": created,
                      "model": model, "choices": [], "usage": usage})

    # ---- endpoints ------------------------------------------------------------------------------

    def do_GET(self):
        st = self.server.state
        path = self.path.split("?", 1)[0]
        if path == "/health":
            # no key needed (api.c:420); busy while the mock would still 503 (api_proto.c:602-608)
            with st.lock:
                busy = st.busy_left > 0
            body = dumps({"status": "ok", "busy": busy, "waiting": 0})
            self._send("200 OK", [("Content-Type", "application/json"),
                                  ("Content-Length", str(len(body))),
                                  ("Access-Control-Allow-Origin", "*"),
                                  ("Connection", "close")], body)
            st.log("GET /health -> 200 busy=%s" % ("true" if busy else "false"))
            return
        if not self._authorized():
            self._json_error("401 Unauthorized", "Missing or wrong API key.",
                             "invalid_request_error", "invalid_api_key")
            st.log("GET %s -> 401" % path)
            return
        if path in ("/v1/models", "/models"):
            self._send_models()
            return
        self._json_error("404 Not Found", "No such endpoint.", "invalid_request_error", None)
        st.log("GET %s -> 404" % path)

    def _send_models(self):
        o = self.server.state.opts
        if o.dual:
            # the package with both: the loaded one has its context window and loaded:true,
            # the other has loaded:false and no context_length (api_proto.c:546-565)
            data = [{"id": o.model_id, "object": "model", "created": 0,
                     "owned_by": "garlic-llm", "context_length": o.context_length,
                     "loaded": True},
                    {"id": o.other_id, "object": "model", "created": 0,
                     "owned_by": "garlic-llm", "loaded": False}]
        else:
            # one model: no "loaded" key at all (api_json_model, api_proto.c:530-538)
            data = [{"id": o.model_id, "object": "model", "created": 0,
                     "owned_by": "garlic-llm", "context_length": o.context_length}]
        body = dumps({"object": "list", "data": data})
        self._send("200 OK", [("Content-Type", "application/json"),
                              ("Content-Length", str(len(body))),
                              ("Access-Control-Allow-Origin", "*"),
                              ("Connection", "close")], body)
        self.server.state.log("GET /v1/models -> 200 (%d model%s)" % (len(data), "" if len(data) == 1 else "s"))

    def do_OPTIONS(self):
        # the browser preflight (api.c:411-419)
        self._send("204 No Content", [("Access-Control-Allow-Origin", "*"),
                                      ("Access-Control-Allow-Headers", "Authorization, Content-Type, *"),
                                      ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
                                      ("Access-Control-Allow-Private-Network", "true"),
                                      ("Access-Control-Max-Age", "86400"),
                                      ("Content-Length", "0"),
                                      ("Connection", "close")])

    def do_POST(self):
        st = self.server.state
        o = st.opts
        path = self.path.split("?", 1)[0]
        if not self._authorized():
            self._json_error("401 Unauthorized", "Missing or wrong API key.",
                             "invalid_request_error", "invalid_api_key")
            st.log("POST %s -> 401" % path)
            return
        if path != "/v1/chat/completions":
            self._json_error("404 Not Found", "No such endpoint.", "invalid_request_error", None)
            st.log("POST %s -> 404" % path)
            return
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
        except ValueError:
            length = 0
        if length > MAX_BODY:
            # the real API reads and drops the rest so the client can read the answer (api.c:315-325,398-403)
            self._json_error("413 Payload Too Large",
                             "The request body is larger than 1 MiB, the most the API reads.",
                             "invalid_request_error", "request_too_large")
            left = length
            while left > 0:
                chunk = self.rfile.read(min(left, 65536))
                if not chunk:
                    break
                left -= len(chunk)
            st.log("POST /v1/chat/completions -> 413 (%d bytes)" % length)
            return
        body = self.rfile.read(length) if length else b""
        cr, err = parse_chat(body)
        if err:
            self._json_error("400 Bad Request", err, "invalid_request_error", "invalid_body")
            st.log("POST /v1/chat/completions -> 400 invalid_body (%s)" % err)
            return
        # busy: the queue is full (api.c:363-377); the first --busy requests get the 503
        with st.lock:
            busy = st.busy_left > 0
            if busy:
                st.busy_left -= 1
                left = st.busy_left
        if busy:
            self._json_error("503 Service Unavailable",
                             "Too many requests are waiting for the model.",
                             "server_error", "busy",
                             [("Retry-After", str(o.retry_after))])
            st.log("POST /v1/chat/completions -> 503 busy (Retry-After %d), %d more to serve"
                   % (o.retry_after, left))
            return
        try:
            self._answer(cr)
        except (BrokenPipeError, ConnectionResetError, OSError):
            # the client left mid-reply, as api_client_gone sees it (api.c:109-124)
            st.log("POST /v1/chat/completions -> the client left mid-reply")

    def _answer(self, cr):
        st = self.server.state
        o = st.opts
        # the last user message: the prompt text, and the /think switch read from it (api_run.inc:285)
        last_user = None
        for m in cr["messages"]:
            role = m.get("role")
            if role == "developer":
                role = "system"
            if role not in ("system", "assistant", "tool"):
                role = "user"   # anything else is the user's (api_role, api_run.inc:190-194)
            content = m.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            if not isinstance(content, str):
                content = ""
            if role == "user":
                last_user = content
        prompt_text = last_user or ""
        switch = think_switch(last_user) if last_user is not None else -1
        if switch >= 0:
            think = bool(switch)
        elif cr["think"] is not None:
            think = cr["think"]
        else:
            think = o.default_think   # the console's own setting would decide (api_run.inc:714)
        # tokens: the answer is capped by max_tokens, which makes finish "length" (api_run.inc:807,892)
        n_answer = o.answer_tokens
        if cr["max_tokens"] is not None:
            n_answer = min(n_answer, cr["max_tokens"])
        finish = "length" if (cr["max_tokens"] is not None and n_answer >= cr["max_tokens"]) else "stop"
        n_reason = o.reasoning_tokens if think else 0
        prompt_tokens = o.prompt_tokens if o.prompt_tokens > 0 else max(1, len(prompt_text) // 4)
        with st.lock:
            if o.cached_tokens >= 0:
                cached = min(o.cached_tokens, prompt_tokens)
            elif st.last_prompt is not None and st.last_prompt == prompt_text:
                cached = prompt_tokens   # the same prompt again: the saved prefix is reused (api_run.inc:531-541)
            else:
                cached = 0
            st.last_prompt = prompt_text
            st.count += 1
            rid = "chatcmpl-%d" % st.count   # (the real ids are "chatcmpl-<time><count>", api_run.inc:752)
        created = int(time.time())
        model = o.model_id   # any unknown name is answered by the loaded model (api.c:89-93)
        rtoks = [REASONING_WORDS[i % len(REASONING_WORDS)] for i in range(n_reason)]
        atoks = [ANSWER_WORDS[i % len(ANSWER_WORDS)] for i in range(n_answer)]
        completion = n_reason + n_answer   # (produced + think_n, api_run.inc:980)
        usage = usage_dict(prompt_tokens, cached, completion, n_reason)
        st.log("POST /v1/chat/completions stream=%s include_usage=%s max_tokens=%s think=%s (%s) "
               "prompt %d chars -> %d reasoning + %d answer tokens, cached %d, finish %s"
               % (cr["stream"], cr["include_usage"], cr["max_tokens"], think, cr["think_fields"],
                  len(prompt_text), n_reason, n_answer, cached, finish))
        # prefill: the real API reads the whole prompt before the first byte (api_run.inc:757,787-790)
        time.sleep(o.prefill_delay)
        if cr["stream"]:
            self._stream_reply(rid, model, created, rtoks, atoks, finish, usage,
                               cr["include_usage"], o.error_after)
        else:
            time.sleep(o.token_delay * (n_reason + n_answer))
            self._whole_reply(rid, model, created, "".join(rtoks), "".join(atoks), finish, usage)
        with st.lock:
            st.chat_served += 1

    def _stream_reply(self, rid, model, created, rtoks, atoks, finish, usage, include_usage, error_after):
        w = self.wfile
        # the headers exactly as the real API writes them (api_run.inc:788-789): no Server/Date
        w.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                b"Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")
        w.flush()
        self.close_connection = True
        o = self.server.state.opts
        # the first chunk carries only delta.role (api_run.inc:792-796)
        self._event(self._chunk(rid, model, created, {"role": "assistant"}, None))
        gone = False
        sent = 0
        for tok in rtoks:
            time.sleep(o.token_delay)
            self._event(self._chunk(rid, model, created, {"reasoning_content": tok}, None))
            sent += 1
            if error_after and sent >= error_after:
                gone = True
                break
        if not gone:
            for tok in atoks:
                time.sleep(o.token_delay)
                self._event(self._chunk(rid, model, created, {"content": tok}, None))
                sent += 1
                if error_after and sent >= error_after:
                    gone = True
                    break
        if gone:
            # an engine error mid-reply: the error goes in the stream, no finish/usage/[DONE]
            # (api_run.inc:986-992)
            self.server.state.log("POST /v1/chat/completions -> error event after %d content "
                                  "events, stream cut (no finish/usage/[DONE])" % sent)
            self._event(dumps({"error": {"message": "The engine stopped mid-reply (mock).",
                                         "type": "server_error", "code": None}}))
            return
        # the last chunk: an empty delta and the finish_reason (api_run.inc:972-976)
        self._event(self._chunk(rid, model, created, {}, finish))
        if include_usage:
            # the usage chunk before [DONE] (api_run.inc:977-983)
            self._event(self._usage_chunk(rid, model, created, usage))
        # the exact 14 bytes (api_run.inc:984)
        w.write(b"data: [DONE]\n\n")
        w.flush()

    def _whole_reply(self, rid, model, created, rtext, atext, finish, usage):
        # api_json_completion (api_proto.c:610-641) + the headers (api_run.inc:1009-1011)
        message = {"role": "assistant", "content": atext}
        if rtext:
            message["reasoning_content"] = rtext
        body = dumps({"id": rid, "object": "chat.completion", "created": created, "model": model,
                      "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                      "usage": usage})
        self._send("200 OK", [("Content-Type", "application/json"),
                              ("Content-Length", str(len(body))),
                              ("Access-Control-Allow-Origin", "*"),
                              ("Connection", "close")], body)


def main():
    ap = argparse.ArgumentParser(description="Mock of the garlic-llm console API for dry-running "
                                             "pc/bench_api.py (see the top of this file)")
    ap.add_argument("--host", default="127.0.0.1", help="listen address (default: %(default)s)")
    ap.add_argument("--port", type=int, default=18081, help="listen port (default: %(default)s)")
    ap.add_argument("--model-id", default="Garlic", help="the model id in /v1/models (default: %(default)s, the real default)")
    ap.add_argument("--other-id", default="Garlic-Other", help="the second model's id with --dual")
    ap.add_argument("--context-length", type=int, default=16384, help="context_length in /v1/models (default: %(default)s, the real default)")
    ap.add_argument("--dual", action="store_true", help="report two models with loaded:true/false (the dual package)")
    ap.add_argument("--key", default=None, help="require Authorization: Bearer <key> on /v1/* (401 otherwise)")
    ap.add_argument("--busy", type=int, default=0, help="serve 503 busy with Retry-After this many times before succeeding")
    ap.add_argument("--retry-after", type=int, default=5, help="the Retry-After seconds in the 503 (the real API sends 5)")
    ap.add_argument("--prefill-delay", type=float, default=0.2, help="seconds the fake prompt read takes, before the first byte")
    ap.add_argument("--token-delay", type=float, default=0.01, help="seconds per generated token (sets the decode rate)")
    ap.add_argument("--answer-tokens", type=int, default=48, help="tokens of the fake answer (capped by max_tokens)")
    ap.add_argument("--reasoning-tokens", type=int, default=24, help="tokens of the fake reasoning when thinking is on")
    ap.add_argument("--prompt-tokens", type=int, default=0, help="fixed prompt_tokens in usage (0: estimate len/4)")
    ap.add_argument("--cached-tokens", type=int, default=-1,
                    help="fixed cached_tokens in usage (-1, the default: auto, the same prompt again "
                         "reports the whole prefix as cached)")
    ap.add_argument("--no-default-think", action="store_true",
                    help="reasoning off unless the request asks for it (the console's setting would decide)")
    ap.add_argument("--error-after", type=int, default=0,
                    help="send an error event inside the stream after this many content events "
                         "(reasoning + answer deltas; 0: never)")
    ap.add_argument("--exit-after", type=int, default=0,
                    help="exit after this many chat completions (0: run until killed)")
    o = ap.parse_args()
    o.default_think = not o.no_default_think

    st = State(o)
    server = ThreadingHTTPServer((o.host, o.port), Handler)
    server.state = st
    server.daemon_threads = True

    def watcher():
        if not o.exit_after:
            return
        while st.chat_served < o.exit_after:
            time.sleep(0.05)
        server.shutdown()

    threading.Thread(target=watcher, daemon=True).start()
    print("[mock] listening on http://%s:%d (model %s%s; thinking default %s)"
          % (o.host, o.port, o.model_id, " + " + o.other_id if o.dual else "",
             "on" if o.default_think else "off"), flush=True)
    try:
        server.serve_forever(poll_interval=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    print("[mock] done: %d chat completion(s) served" % st.chat_served, flush=True)


if __name__ == "__main__":
    main()
