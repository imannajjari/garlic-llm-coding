# PLAN — Garlic LLM "coding-ready" build for PS4 (large context + speed)

Goal: a slim, fast build of garlic-llm on Qwen3.5-9B (or a confirmed replacement model), optimized
only for API/OpenCode use: remove everything that wastes RAM/GPU, speed up long-context decode,
and run 64K context. Environment: jailbroken PS4, app on /data, built with `build_chat.py` +
OpenOrbis, uploaded with `--upload`.

---

## Code-review findings (basis of the plan)

### RAM consumers
| Item | Size | Kind | Decision |
|---|---|---|---|
| Weights block (9B) | ~4654 MiB | direct, resident | cannot remove (core of the work) |
| TurboQuant KV cache | 264 MiB @32K / 528 MiB @64K | resident | keep — this is the goal, large context |
| Dictation weights (ASR/Parakeet) | ~338 MiB | **flexible RAM, loaded at startup in the 9B build** (ui.c:414: "leaves ~20 MiB free") | **remove in the coding build** → biggest freeable chunk |
| S3Gen TTS | 95 MiB | on-demand (lend) | remove in the coding build |
| MicroPython heap | up to 64 MiB | on-demand, freed after each run | remove module + assets |
| Disk conversation cache | quota 768 MiB / reserve 1024 MiB | disk + RAM metadata | shrink defaults for API-only use |
| `api_snap` + pin state | small | RAM | keep (useful cache) |

### Speed bottleneck (confirmed diagnosis, from the console's own numbers: engine_attn.inc:16-20)
- Long-context decode: ~2 ms **fixed cost per layer** (dispatch + `CS_PARTIAL_FLUSH` + L2 acquire +
  merge, engine_attn.inc:168-174) → ×8 layers ≈ **~16 ms per token at every context length**.
- Scan slope: ~0.63 µs/position/layer ≈ **~1% of console bandwidth** (IPC≈0.1; ~90% stalls).
  Root causes in `shaders/attn_long_body.h`:
  1. One wave per SIMD (ATTN_WAVES_9B=72) → every stall idles the SIMD.
  2. q is loaded from global memory inside the inner loop (~256 16-byte loads per tile per lane;
     all lanes read the same address).
  3. ~384 LDS reads (LUT) + 6-8 barriers per tile at occupancy=1.
  4. The 4-deep prefetch (`wr[4]`, `ur[4]`) does not fully cover DRAM latency.
- Prefill is compute-bound (~62 tok/s) — not improved by these fixes; the earlier cache-side advice stands.

---

## Phase 0 — GitHub fork
- [x] `gh repo create imannajjari/garlic-llm-coding --public` created; push main + branch `coding-ready`.
- [ ] Work branch: `coding-ready`; commits per phase on that branch.

## Phase 1 — slim build (remove extra RAM/GPU)
Goal: `build_chat.py --coding` (new flag, e.g. `GARLIC_CODING` / `GARLIC_SLIM`):
- [ ] Remove dictation/ASR: drop the ~338 MiB flexible-RAM load at startup (asr/dictation paths in
      main.c/settings.inc) → frees ~338 MiB of flexible RAM for larger KV or more direct memory.
- [ ] Remove voice mode/TTS (S3Gen, `engine_kv_lend`, `voice_tts.inc`) and R1 Run Python
      (`pyrun.c`, modules in `chat/assets/py`).
- [ ] Drop unused assets from the PKG: `s3g_voice*.bin`, `asr_*`, `t3*`, `tts_tok.bin`, `ja_kana.bin`,
      extra fonts (smaller PKG; not RAM, but faster uploads).
- [ ] API-only cache defaults: smaller disk quota/reserve; `slots` suited to 64K.
- [ ] Reallocate freed RAM: update `pc/budget_9b.py` with the new numbers and pin KV at **64K**
      (64K kernels are built with `export_kernels_9b.py --blocks=8` → `kernels64.bin`).
- [ ] Check `mem_param.c`: can FLEX_MIB be lowered now that flexible RAM is mostly free?
- [ ] Keep the UI simple for the coding mode (no voice/py screens) — or leave it untouched if the
      module removal is done cleanly with `#ifdef`s.

## Phase 2 — decode speed (attention kernels)
In order of impact/risk (all in `shaders/attn_long_body.h` + `attn_long.h` + `chat/engine_attn.inc`):
- [ ] **2.1 Remove the per-layer global flush+sweep**: per-chunk atomic counter (the last wave to
      reach a chunk does the merge) or fuse the merge. Expected: **~-16 ms per token at every
      context length**. Lowest-risk win.
- [ ] **2.2 q into LDS once per wave** (removes ~256 loads per tile).
- [ ] **2.3 128-position tiles** (`ATT_BLOCK`) → halves barriers/fixed cost per position.
- [ ] **2.4 Deeper prefetch / double-buffering between tiles** (cover DRAM latency with the next
      tile's softmax).
- [ ] **2.5 (optional, quality decision) fp16x2 packed FMA** — breaks the "to the bit" numbers.
- [ ] **2.6 (optional, product decision) windowed attention for the 9B** using the existing
      `attn_tqw_*` kernels → scan cost becomes constant over `win`. Quality loss at long context;
      flag-gated only.
- Acceptance criteria: on-console benchmark — tok/s at 1K/8K/14K/32K before and after. Target:
  32K from ~5 → **13-20 tok/s**, 8K → **25+**.

## Phase 3 — replacement model (agent research: DONE)
Summary of the result:
- **Qwen3.8-27B *is* Ternary Bonsai 2.5 27B** (README + HF confirm: `base_model: Qwen/Qwen3.8-27B`)
  — the 27B slot already runs it; non-ternary 4-bit would be ~14-15 GiB → **not feasible**
  (ceiling ~4.9 GiB).
- **No 4-30B model beats the 9B on both large context and speed** — the honest answer: the 9B is
  the sweet spot.
- Real options, ranked:
  1. **Keep Qwen3.5-9B** as the default (the basis of this plan).
  2. **Fine-tune of Qwen3.5-9B** (coding-focused or abliterated) with identical shapes/tokenizer →
     low effort (hours; scripted pipeline: `checkpoint.py` → Modal → `convert_9b_q4s.py` →
     `upload_model.py`). Same 41 tok/s, 32K/65K, 4.32 GiB. Best "better quality" path for coding.
  3. **Bonsai 2.5 27B PTQ1_0 variant** (e.g. AtomicChat Uncensored / Heretic) via
     `variant_27b.py --check` → ~1 h effort; but 17 tok/s and 32K — worse on both priorities.
  4. **Qwen3.5-4B** (`--4b` exists but unreleased) if raw speed matters more than quality.
- Not feasible (honestly): Qwen3.8/3.5-27B @4-bit (RAM), 27B ternary without public PTQ1_0 weights
  (no quantizer in the repo), any MoE or non-qwen3_5 architecture (new kernels — weeks of work).
- Worth a 10-minute check: `sahenjp/Ternary-Bonsai-2.5-27B-QSA-GGUF` (claims 256K sparse attention)
  — test with `variant_27b.py --check`; QSA may not fit the converter's dense/window assumptions.
- **Suggested decision for the user: keep the 9B model; if quality is wanted, convert to a coding
  fine-tune in a later phase.**

## Phase 4 — delivery
- [ ] `python build_chat.py --coding --upload` and on-console test: `/v1/models`
      (context_length=65536), speed benchmark, real OpenCode test.
- [ ] Final commit + push to the fork + change notes in README/PR.

## Risks
- Numerical kernel changes (2.5) break quality — flag-gate only.
- 2.1 must respect the correctness of `CS_PARTIAL_FLUSH`/acquire (the fix at lines 168-175);
  the atomic replacement must guarantee the same ordering.
- Module removal must go through `#ifdef`s so the main (chat/voice) path stays intact — two builds
  from one codebase.
- Final IPC/bandwidth numbers to be confirmed with on-console counters; the direction of the
  problem is certain, the magnitudes are estimated.
