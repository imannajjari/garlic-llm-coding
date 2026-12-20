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
  merge, engine_attn.inc:176-194) → ×8 layers ≈ **~16 ms per token at every context length**.
- Scan slope: ~0.63 µs/position/layer ≈ **~1% of console bandwidth** (IPC≈0.1; ~90% stalls).
  Root causes in `shaders/attn_long_body.h`:
  1. One wave per SIMD (ATTN_WAVES_9B=72) → every stall idles the SIMD.
  2. q is loaded from global memory inside the inner loop (~256 16-byte loads per tile per lane;
     all lanes read the same address).
  3. ~384 LDS reads (LUT) + 6-8 barriers per tile at occupancy=1.
  4. The 4-deep prefetch (`wr[4]`, `ur[4]`) does not fully cover DRAM latency.
- Prefill is compute-bound (~62 tok/s) — not improved by these fixes; the earlier cache-side advice stands.

---

## Phase 0 — GitHub fork (done)
- [x] `gh repo create imannajjari/garlic-llm-coding --public` created; push main + branch `coding-ready`.
- [x] Work branch: `coding-ready`; commits per phase on that branch.
- [x] Rebased onto upstream 1.23 (`6b7dee7`, 2026-12-20): 23 commits replayed, 2 conflicts resolved in the
      main session — `chat/api_run.inc` (single copy: 1.23's tip-aware structure kept, the question's copy
      from API_SCRATCH, the in-memory tip falls back to disk in coding) and `tests/api_run_test.c` (keep both).
      Force-pushed to `coding/coding-ready`; the pre-rebase tip `657aaff` is saved on `coding-ready-backup`.
      coding/kimi VERSION fixed to 1.23 (`32b3f4b`) — the rebase had left them at 1.22 while upstream bumped
      only the default build.

### Upstream PRs (survey, Dec 2026)
None of the 4 open PRs on `leonardo-alegria/garlic-llm` will be merged into the fork:
- **#55** (close-application fix + `EXT_ASK` for the 4B build) — independently measured the 128 MiB flex → 4974 MiB
  block recipe on a base PS4 FW 12.02, which corroborates `FLEX_MIB_CODING`/`BLOCK`; not needed, since the coding
  build still asks for the second block.
- **#50** (web-chat model menu for the dual package) — irrelevant: the coding build has a single model.
- **#40** (20K/24K without the second block, keeping voice) — superseded by the coding approach; huge diff with
  binary kernels.bin.
- **#25** (stripped /v1 build, MTP head in its own block, keepctx, hot-swap) — closest in spirit, but an old base,
  huge conflicting diff and patch scripts; its MTP-in-own-block idea is already implemented better here via
  `spec_lend` + `spec_used` in the engine block's free memory.

## Phase 1 — slim build (remove extra RAM/GPU) (done; committed `47ea89d`+`4942c2b`; compiled — both PKGs build)
Goal: `build_chat.py --coding` (new flag, e.g. `GARLIC_CODING` / `GARLIC_SLIM`):
- [x] Remove dictation/ASR: the coding build never calls `asr_start`/`t3_init` at boot and the dictation button
      toasts instead — the ~338 MiB flexible-RAM load is gone (main.c boot `#elif defined(GARLIC_CODING)`).
- [x] Remove voice mode/TTS (S3Gen, `engine_kv_lend`, `voice_tts.inc` stays compiled but dormant: its paths are
      unreachable) and R1 Run Python: `pyrun.c` and the MicroPython sources are not compiled
      (`build_chat.py compile_all`), and every `py_*`/`run_python` reference in main.c is inside a
      `GARLIC_CODING` guard.
- [x] Drop unused assets from the PKG (`NOT_CODING = NOT_27B + asr* + py`): `s3g_voice*.bin`, `s3g.idx`, `asr_*`,
      `t3*`, `tts_tok.bin`, `ja_kana.bin`, `ru_stress.bin`, `chat/assets/py`. The fonts are NOT extra: ui.c loads
      all six (font, bold, italic, small, big, mono), so nothing more to drop.
- [ ] API-only cache defaults: smaller disk quota/reserve; `slots` suited to 64K. **Not done** — the defaults
      (2 slots, 768 MiB quota, 1024 MiB reserve, api_run.inc) still work for the coding build; with 64K one long
      conversation file is ~0.6 GiB (state 50 MiB + ~8 KiB/position of cache), so the quota holds ~1 full 64K
      conversation; tune per console with /data/garlic_conv.txt rather than change the shipped defaults blindly.
- [x] Reallocate freed RAM: `pc/budget_9b.py --coding` (BLOCK 4974 MiB, +746 free at 32K without the second
      block, MTP head 251 MiB fits in the block's free memory via `spec_lend`; 64K in the engine block alone:
      phase 1b below).
      `kernels64.bin` is built and shipped (`export_kernels_9b.py --blocks=8`, in chat/assets_9b, distinct from
      kernels.bin).
- [x] Check `mem_param.c`: FLEX_MIB lowered to **128** for the coding build (`FLEX_MIB_CODING`, build_chat.py);
      mem_param.c itself is generic (direct memory = 5248 − (FLEX + 64) MiB on a base PS4). **Watch on console**:
      malloc's ~80 MiB + the API state copy ~51 MiB ≈ 131 MiB > 128 declared — if the boot log says
      "api: no flexible memory for the state copy", raise FLEX_MIB_CODING to 160.
- [x] Keep the UI simple for the coding mode: done with `#ifdef`s — voice/dictation/Python buttons toast
      (S_ASR_OFF / S_PY_UNAVAILABLE), no "R1 Run Python" hint (`view.can_run = 0`), the default 9B/27B/4B builds
      are byte-for-byte the old paths (API_SCRATCH == eng.asr.ws_begin, eng_tail_mb 376, tts_boot called).

### Phase 1 status (Dec 2026)
Implemented and verified by review (diff 47ea89d + fixes): the `GARLIC_CODING` flavor end to end — build flag with
its own title (PSAI00003) and conflict checks, asset exclusion, pyrun/MicroPython not compiled, api_scratch
(flexible-memory state copy, `api_scratch_alloc` after the model loads, all conv/snap paths guarded when it is
missing), `eng_tail_mb = 0`, the MTP head in the engine block's free memory (`spec_lend` coding branch +
`spec_used()`), tts_boot skipped, and `budget_9b.py --coding`. Fixes on top of the commit: the coding `spec_lend`
sized the head region as `mem_size − base` where base is an absolute GPU address (underflow: both the 96 MiB floor
and spec_load's fits-check were defeated — could write a 251 MiB head past a nearly-full block); now
`mem_size − off` with `eng.next = off + align(spec_used())`. Also: no R1 hint in the coding build, budget's coding
voice row formatting.
**Compile status (2026-12-20)**: the toolchain is installed (Zig 0.14.1, OpenOrbis, .NET) and BOTH PKG builds
compile (default 47.9 MB; coding 40.2 MB, slim assets; rebuilt with the phase-2 kernels). **Needs the console**:
boot `python build_chat.py --coding`, watch the boot log for the api_scratch size line (flex risk above),
"MTP head in the engine block's free memory" or its graceful fallback, `/v1/models` context_length, and a 64K
conversation with the second block. The default 9B build was diff-reviewed to behave exactly as before, and is
now recompiled.

## Phase 1b — 64K without the second memory block (implemented `af36283`; compiled; needs console)
Done on this branch (committed `af36283`; the review verdict was safe-to-commit and its two Low findings were
fixed before the commit):
- engine.c load_kernels: under `GARLIC_CODING`, kernels64.bin is taken with or without the second block (the other
  builds keep the `eng_ext_addr && eng_ext_size >= SPREAD_64K_MIB` gate exactly as it was). `/data/garlic_ctx.txt`
  still gates it: an explicit smaller request keeps kernels.bin and the smaller context.
- engine.c engine_init: a coding-only `else if` after the spread branch sets max_seq = 64K when kernels64.bin's tq64
  attention is there and the context allows. The spread path (weights over both blocks, resident rowtab, pin_buf) is
  untouched and still preferred when the console grants the block; coding with a granted block behaves as before
  (only a block under 512 MiB now also gets 64K, and engine.c's relayout gives way to 32K if it does not fit).
- What 64K without the block gives up — it does not fit the margin, and both degrade gracefully without changes:
  the resident embedding rows (144 MiB: rows come from the disk on a cache miss, ~17 ms each, exactly as at 32K
  without the block) and the API's second saved state (pin_buf stays 0; engine_pin_save fails, api_can_pin says no).
  The system-prompt snapshot is unaffected: at 64K snap_buf is the cache's last 8192-position block, no extra memory.
- Fit (pc/budget_9b.py --coding, new "64K, sin segundo bloque" column and fit section): block 4974 MiB; model ready
  at 64K in one block ~4508 (4228 at 32K + 264 cache + 16.1 parts/RoPE); free ~466; the MTP head with its draft
  table inside its own block (no rowtab, engine_spec.inc spec_layout) ~284 → ~181 MiB of margin (spec_lend's floor
  is 96). If the layout still does not fit, engine.c's relayout falls back to 32K as before.
- main.c: the eng_tail_mb comment updated (it said the coding build stays 32K without the block). Every change is
  inside `#ifdef GARLIC_CODING`: the default 9B/27B/4B builds behave exactly as before.
**Needs the console**: build + boot `python build_chat.py --coding` where the second block is not granted; watch the
log for "64K kernels: kernels64.bin", "coding: 64K of context in the engine block alone", context 65536 in the ready
line, the MTP head's ~284 MiB (or its graceful fallback), and a conversation past 32K. Also re-check a console WITH
the block: the spread path must still give 64K (unchanged).

## Phase 2 — decode speed (attention kernels) — 2.1/2.2 implemented `76f6402`, kernels regenerated `3562101`; console A/B pending
In order of impact/risk (all in `shaders/attn_long_body.h` + `attn_long.h` + `chat/engine_attn.inc`):
- [x] **2.1 Flush toggle (engine-side)** — implemented: `g_attn.flush` (default 1) + the word `noflush` in
      /data/garlic_attn.txt skips the manual `CS_PARTIAL_FLUSH` + L2 acquire between attn_long_go's two
      dispatches (~2 ms/layer, ~16 ms/token). The per-chunk atomic counter was REJECTED after analysis:
      gfx6 has no store→atomic ordering, the tree's only atomic precedent is RELAXED, and the 1.21 race
      proves chunk writes are unordered until the L2 sweep. **Measurement toggle only** — the default stays
      the safe one; ship noflush only if the console A/B shows logits stay correct.
- [x] **2.2 q into LDS once per wave** — implemented: `local float ql[NR*NH*TQ_D]`, one coalesced atq_f4
      load per lane before the tile loop, one BARRIER covers cb+ql, inner loops read two atq_f2 LDS vectors
      (same values, same FMA order → bit-identical); `ATQ_MAXV` 16→12 (max NV is 12) keeps the largest kernel
      at 15 796 B LDS = exactly 4 waves/CU; `ATQ_SCHED()` (sched_barrier, no-op off-AMDGCN) holds the VGPR
      counts. Numerics gate PASSED on this PC (Intel OpenCL vs float64): attn_tq_test 542/542, worst
      relative error 1.73e-05 vs the old path's 2.57e-05; attn64_9b_test result in the commit message.
      Needs console: occupancy/VGPR confirmation (pc/console_attn.py) and the ql-alignment caveat.
- [ ] **2.3 128-position tiles** (`ATT_BLOCK`) — BLOCKED: structural body rewrite (2 positions/lane),
      ATT_BLOCK lives in shaders/attn.h outside the kernels, engine.c sizes attn_part for 64, LDS ~19 KiB at
      NV=12 → 3 waves/CU; unverifiable without the console compiler. Design sketch in attn_long_body.h.
- [ ] **2.4 Deeper prefetch / double-buffering** — SKIPPED: ~8 more VGPRs risks the spill (unsupported on
      the PS4 runtime); occupancy is LDS-bound at 4 waves/CU anyway.
- [ ] **2.5 (optional, quality decision) fp16x2 packed FMA** — breaks the "to the bit" numbers.
- [ ] **2.6 (optional, product decision) windowed attention for the 9B** using the existing
      `attn_tqw_*` kernels → scan cost becomes constant over `win`. Quality loss at long context;
      flag-gated only.
- **Export blocker — RESOLVED (2026-12-20):** every zig tested for the amdgcn export: 0.14.1 (1 spill:
  `swar_mv8_w4_r2_o5` 116 B), 0.15.1 (2), 0.16.0 (3), 0.17.1 (2) — rejected; **0.13.0 is spill-free**
  (174 kernels, zero spills at TQ_BLOCKS 4 and 8), and exporting the e1483b2 shader sources (the ones the
  shipped binaries were built from) with it reproduces **both shipped binaries byte-for-byte** (hashes
  match) → 0.13.0 is the author's compiler; pin it for the export via the `GARLIC_TOOLCHAIN` override (the
  C build stays on 0.14.1). The phase-2-shader exports are ready and PC-verified (`console_attn` BIEN +
  `swar_groups` 72/0); their diff vs the shipped ones is exactly the phase-2 change: 16 `attn_tq*` kernels
  substantive (LDS 4 608 → ≤15 872 B; `r2h6` 156 and `r3h4` 152 VGPRs vs the 1.21's 128 — over 128, so one
  wave per SIMD instead of two; the 9B's default 72 waves are one per SIMD either way and stay fully resident,
  but a dispatch above 72 waves loses residency — the console A/B decides). DONE (`3562101`): `kernels.bin`/`kernels64.bin`
  regenerated with the repo script + 0.13.0 — hashes byte-identical to the verified exports, console_attn
  BIEN + swar_groups 72/0 on the committed files; console A/B before any speed claim.
- Acceptance criteria: on-console benchmark — tok/s at 1K/8K/14K/32K before and after. Target:
  32K from ~5 → **13-20 tok/s**, 8K → **25+**. Honest estimate after 2.1+2.2: 2.1 alone ≈8% at 32K;
  the jump needs 2.2's stall removal confirmed on the real GPU (the ~0.63 µs/position/layer scan slope was
  only partially attacked; 2.3/2.4 hold the rest of the headroom).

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
- **Status (2026-12-20):** `build_chat.py --kimi` exists — the coding build under its own title "Garlic LLM
  Kimi" (PSAI00004/04, test PSAI00031), installing next to the coding app and the 9B without conflicting.
  The candidate's Modal convert awaits the user's token; the converted weights (stock names, identical shapes)
  then go through `build_chat.py --kimi --full` into the third PKG. The drop-in alternative (models folder on
  /data, no PKG rebuild) is documented in docs/finetune-9b.md.

## Phase 4 — delivery (blocked — no console access; the checklist lives in RESUME.md)
- [ ] `python build_chat.py --coding --upload` and on-console test: `/v1/models`
      (context_length=65536), speed benchmark, real OpenCode test.
- [x] Final commit + push to the fork (`32b3f4b` on `coding-ready`) + change notes in the README's fork note.
- [x] PC-buildable PKGs built (2026-12-20): default slim = the update for the installed app (PSAI00001,
      47.9 MB, reuses the /data weights), coding slim (PSAI00003, 40.3 MB), stock full with the weights
      inside (4.9 GB). The Kimi full PKG awaits the convert.

## Risks
- Numerical kernel changes (2.5) break quality — flag-gate only.
- 2.1 must respect the correctness of `CS_PARTIAL_FLUSH`/acquire (the fix at lines 168-175);
  the atomic replacement must guarantee the same ordering.
- Module removal must go through `#ifdef`s so the main (chat/voice) path stays intact — two builds
  from one codebase.
- Final IPC/bandwidth numbers to be confirmed with on-console counters; the direction of the
  problem is certain, the magnitudes are estimated.
