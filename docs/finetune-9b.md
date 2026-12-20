# Fine-tuning Qwen3.5-9B into a coding variant (PS4)

Goal: a coding-specialized Qwen3.5-9B that the PS4 app runs **unchanged** — same
shapes, tokenizer and q4s file format, so the shipped kernels.bin, model.idx and
the app's own checks all still apply. The repo already has a scripted path for
"another model with Qwen3.5-9B's shapes (a fine-tune of it)". Verified against
the source on 2026-12-20; anything not verified is marked *(est.)*. PLAN.md
phase 3 ranked this as the best low-effort quality upgrade.

## 1. The pipeline, verified end to end

1. **Check the checkpoint.** `python pc/checkpoint.py <owner/name[@rev]>` (or a
   local folder) runs on the PC, reading the HF repo by byte ranges. It demands
   sharded safetensors with `model.safetensors.index.json`
   (pc/checkpoint.py:104-107), Qwen3.5-9B's exact config — 32 layers, hidden
   4096, vocab 248320, the 3-linear + 1-full attention pattern, untied lm_head
   (pc/checkpoint.py:26-33, 201-234) — and the names/shapes/dtypes (BF16/F16/F32)
   of every tensor the converters read, under the prefix `model.language_model.*`
   or `model.*` (pc/checkpoint.py:41-76, 110-111). It reports whether the repo
   carries the MTP head's `mtp.*` tensors (pc/checkpoint.py:115). Gated repos
   need `HF_TOKEN` (pc/checkpoint.py:11-12).
2. **Quantize on Modal.** `python -m modal run pc/modal_qwen35_9b.py::convert
   --src <owner/name>` re-runs the check locally first, then a Modal **CPU**
   function (16 cores, 64 GiB, 2 h cap — pc/modal_qwen35_9b.py:54-55) downloads
   the repo and writes `out/<name>-mix.bin` + `.json` to the volume
   `garlic-hf-cache`: MLP gate/up in q3i, everything else q4i, embeddings as
   q4row (pc/modal_qwen35_9b.py:98-152). It does **not** convert the MTP head
   (pc/convert_9b_q4s.py:407). Download both files into `models/`
   (pc/modal_qwen35_9b.py:229-232).
3. **Build the app's folder.** `python pc/convert_9b_q4s.py
   --mix=models/<name>-mix.bin --out=models/<name> --src=<owner/name>`
   (pc/convert_9b_q4s.py:14-21, 474-491): re-checks the checkpoint, re-lays out
   every matrix as q4s bit-for-bit, trims lm_head to `pc/vocab_order.npy`
   (248 070 token ids — pc/convert_9b_q4s.py:254), and writes
   `models/<name>/qwen3.5-9b-q4s.bin` + `model.idx`, plus the repo's own MTP
   head `qwen3.5-9b-mtp.bin` + `mtp.idx` when the checkpoint has `mtp.*`
   (pc/convert_9b_q4s.py:53-61, 261-287, 406-471). Draft rows: the first
   **ND = 32 768** kept tokens (pc/convert_9b_q4s.py:403, 458-463).
4. **Upload.** `python pc/upload_model.py --model models/<name> [--dry-run]`
   checks the folder exactly as the app will (pc/upload_model.py:83-131) and
   FTPs it to `/data/garlic/models/<name>/`. The app offers the folder at start
   and the user picks it (chat/main.c:2596-2653, chat/models.h:3-11). **No app
   rebuild is needed** — this is the drop-in path.
5. **Ship — two routes.** The upload above is the drop-in route: no PKG rebuild, the folder is
   picked at start. The other route gives the fine-tune its own app: put the converted weights under
   the stock names (`qwen3.5-9b-q4s.bin` + `qwen3.5-9b-mtp.bin`) in `models/` and run
   `python build_chat.py --kimi --full` — the coding build under the title "Garlic LLM Kimi"
   (PSAI00004/04), installing next to the coding app and the 9B without conflicting with either,
   weights inside (/app0/models), 64K context, no voice/dictation/Python.

## 2. What the app reads from the files (why shapes are locked)

- `model.idx` (PMQ5): layers, hidden, intermediate, heads, head_dim, vocab,
  eos/eos2, rope_theta, weights path and size, tensor count, Gated DeltaNet
  fields and flags (chat/engine_index.inc:26-35, 82-90), 308 `<QQIIQI>` records
  (chat/engine_index.inc:129-138); the ids record must match the vocab
  (chat/engine_index.inc:170-172). Kernel shape gates: head_dim 256, heads/kv
  ≤ 4, max_seq multiple of 64 (chat/engine.c:542-546).
- Built-in numbers (parsed from chat/assets_9b/model.idx and mtp.idx): vocab
  248 070 (trimmed), lm_head 248 192 rows (padded to 128, q4s), embedding
  248 320 rows × 2 304 B, weights file **4 641 752 088 B (4.32 GiB)**; mtp.idx:
  nd 32 768, head 130.6 MiB + draft table 72 MiB, 12 records.
  `upload_model.py` requires the folder's weights file to be **exactly** that
  size and its model.idx equal to the built-in one beyond the weights path
  (pc/upload_model.py:96-98, 100-106) — identical shapes give identical records.
- `mtp.idx`: nd is **read from the file** (chat/engine_spec.inc:146), checked
  `nd ≤ vocab`, `nd % 128 == 0` (chat/engine_spec.inc:168). The head's tensors
  and the draft table (first nd rows of lm_head, vocab_order order) come from
  mtp.bin (chat/engine_spec.inc:274-289; chat/engine_rows.inc:6-9, 24-29, 84-85).
- `kernels.bin` / `kernels64.bin` are compiled from the shaders, shape-derived
  not value-derived (pc/export_kernels_9b.py:1-8) — **no rebuild**. `rows_extra.bin`
  lists token ids from `pc/vocab_order_27b.npy`, read from the weights file's
  embedding at boot (pc/rows_extra_9b.py:1-12) — unchanged.
- The tokenizer is a **package asset** (`tokenizer.bin`, exported from the stock
  repo's tokenizer.json — pc/export_chat.py:131-152, chat/main.c:3048-3050); a
  models folder never replaces it, so the fine-tune must keep the stock
  tokenizer. `checkpoint.py` does **not** check this — verify it manually.
- Saved conversations are keyed by a hash of the weights file's bytes, so old
  ones stop being read back after a switch — the code anticipates "weights
  trained again" (chat/engine_conv.inc:46-49, 88-99). No action needed.

## 3. What MUST stay identical

1. config.json: every field in `SHAPE`/`FLOATS`/`LAYER_TYPES`,
   `tie_word_embeddings` false (pc/checkpoint.py:28-33, 215-219).
2. Tensor names, shapes and dtypes for all expected tensors, including
   `lm_head.weight` and `embed_tokens.weight` [248320, 4096] and the MTP head's
   if you ship one (pc/checkpoint.py:41-76). **No vocab resizing, no added
   tokens that shift ids.**
3. The tokenizer: same vocab and same merge sequence (the app's fixed
   tokenizer.bin and the hardcoded ids eos 248046 / eos2 248044 / im_start
   248045 / `</think>` 248069 — pc/convert_9b_q4s.py:356-361,
   chat/engine_spec.inc:300 — assume it).
4. File layout: sharded safetensors + index (pc/checkpoint.py:104-107); the
   text tensors under `model.language_model.*` or `model.*` (pc/checkpoint.py:110).
5. The MTP head is **optional**: without `mtp.*` the app drafts with the
   built-in head (chat/main.c:2644-2652); drafts are verified against the main
   model, so outputs stay correct and only the acceptance rate can drop. Caveat:
   the built-in head's draft table holds the **stock** embedding rows of the
   first 32 768 tokens, and those slots serve the main model's embedding reads
   (chat/engine.c:856-862 via chat/engine_rows.inc:71-76) — a fine-tune that
   changes `embed_tokens` and ships no own head would feed stale embeddings for
   the most frequent tokens. Ship the own head (step 3 does it automatically)
   or leave `embed_tokens` untouched.

## 4. Options, ranked

| # | Option | Effort | Cost | Risk |
|---|---|---|---|---|
| A | Adopt an existing Apache-2.0 coding fine-tune of Qwen3.5-9B | 2-4 h (mostly pipeline + on-console tests) | a few dollars for the Modal convert *(est.)* | quality/behaviour drift until tested on console; community model |
| B | Own LoRA/QLoRA fine-tune on a coding dataset, merge, same pipeline | 1-3 days | $5-50 cloud GPU *(est.)*; QLoRA fits 24 GB, bf16 LoRA ~80 GB, 1-2 epochs of 10-50K samples ≈ 2-8 h on 1×A100/H100 *(est.)* | training stack must support the hybrid qwen3_5 architecture and keep `mtp.*`/vision modules and the tokenizer untouched |
| C | Full fine-tune | high | $100-500+ multi-GPU *(est.)* | MTP head almost certainly not retrained → stale head (acceptance drop only); not worth it |

**Verified candidate for A:** `khazarai/Qwen3.5-9B-Kimi-k3-Distilled` (Apache-2.0,
distilled from Kimi-K3 coding/debugging traces, dataset
`greghavens/kimi-k3-coding-and-debugging-traces`). Checked today with the repo's
own tools: `pc/checkpoint.py` passes (427 tensors, BF16, `model.language_model.*`,
**MTP head present**, param count identical to stock); its tokenizer is
functionally identical to stock — same 248 044 base tokens (0 id differences),
same 247 587 merges, only the JSON serialization differs, plus 7 extra audio/TTS
special tokens text encoding never produces. Its chat template differs from
stock's, but the app builds prompts itself, so only the tokenizer matters.
Quality is unverified until run (section 5, step 5).

For B, unsloth-based fine-tuning of Qwen3.5-9B is evidenced by that repo's own
metadata (base `unsloth/Qwen3.5-9B`, "Unsloth fixes" in its template); datasets
such as OpenCodeInstructions, StarCoder-derived mixes or distillation traces are
candidates — **verify each dataset's license before use** *(unverified)*.

## 5. Step-by-step (recommended: A, then B if quality falls short)

0. **Tokenizer check** (checkpoint.py doesn't do it): compare the fine-tune's
   `tokenizer.json` with the stock's — vocab ids and merge sequence (normalize:
   stock stores each merge as one string, some repos as a 2-list). Identical for
   the candidate above.
1. `python pc/checkpoint.py <owner/name[@rev]>` — must pass; pin a revision.
2. `python -m modal run pc/modal_qwen35_9b.py::convert --src <owner/name>`, then
   `modal volume get garlic-hf-cache out/<name>-mix.bin` and `.json` into
   `models/`. *(est.: a few dollars, under 2 h.)*
3. `python pc/convert_9b_q4s.py --mix=models/<name>-mix.bin --out=models/<name>
   --src=<owner/name>` — the folder with weights + model.idx (+ own MTP head
   when the repo has one). Then `--check` to compare rows against the source
   (pc/convert_9b_q4s.py:12, 372-399).
4. `python pc/upload_model.py --model models/<name> --dry-run`, then without
   `--dry-run` (GoldHEN FTP, `PS4_IP` — pc/upload_model.py:1-13).
5. On console: pick the model at start, read the boot log ("models: …",
   "spec: MTP head ready … draft rows 32768" or "the built-in MTP head drafts"),
   check `/v1/models`, then a real OpenCode coding session; speed must match
   the built-in model (same shapes, same kernels).

## 6. Risks

- **Tokenizer/vocab drift** in a community fine-tune: silent garbage if ids
  move. Mitigated by step 0; `checkpoint.py` already blocks vocab resizing.
- **Missing or stale MTP head**: outputs stay correct (drafts are verified),
  acceptance drops; the stale-embedding caveat (section 3, item 5) only bites
  when `embed_tokens` changed and no own head is shipped.
- **Behaviour drift** of an abliterated/uncensored-style tune (refusals,
  language mixing): test on console before making it the default.
- **Framework gaps for B**: dropping `mtp.*` or the vision tower is survivable
  (extra tensors are ignored; the app falls back to the built-in head), but a
  re-saved model with tied embeddings or a resized vocab fails the check loudly.
  The convert step needs a Modal account; upload needs GoldHEN FTP on the console.

## 7. Open questions (user decisions)

1. Option A (adopt the verified candidate) first, or straight to B (own
   fine-tune)? A is hours, not days, and its shapes/tokenizer/MTP are verified.
2. If B: which dataset(s)/licenses; think vs no-think training format (the app
   supports `/no_think`, docs/opencode-setup.md:45-50)?
3. Budget approval for the Modal convert and (if B) GPU training *(est.)*.
4. Acceptance bar: which coding prompts must the variant pass on console before
   it becomes the default build?
5. Ship as a models-folder variant (no PKG rebuild, picked at start) or replace
   the built-in model in a future PKG? (`--kimi` adds the third route: the fine-tune in
   its own PKG title, no conflict — section 1 step 5.)

## 8. Estimates vs verified

- **Verified (today):** the pipeline and its checks (section 1-2 citations);
  built-in file sizes/fields; stock Qwen/Qwen3.5-9B is Apache-2.0 (4 shards);
  the candidate passes `checkpoint.py` (shapes + MTP) with an identical
  tokenizer, Apache-2.0.
- **Estimates *(est.)*:** Modal convert cost/time; fine-tuning GPU hours and
  cloud prices; dataset licenses (verify per dataset); the candidate's coding
  quality (untested until step 5); unsloth's exact qwen3_5 recipe (evidence is
  indirect, via the candidate repo's metadata).

## Sources

pc/checkpoint.py, pc/modal_qwen35_9b.py, pc/convert_9b_q4s.py, pc/upload_model.py,
pc/export_kernels_9b.py, pc/rows_extra_9b.py, pc/export_chat.py,
chat/engine_index.inc, chat/engine_spec.inc, chat/engine_rows.inc, chat/engine.c,
chat/engine_conv.inc, chat/main.c, chat/models.h, docs/opencode-setup.md;
Hugging Face APIs for Qwen/Qwen3.5-9B and khazarai/Qwen3.5-9B-Kimi-k3-Distilled
(2026-12-20); tokenizer comparison run locally against both tokenizer.json files.