# Local testing — what runs on the PC, what needs the console

The repository's tests that do not need the PS4 run here with `pc/test_local.py`. This page says what they
cover, what they cannot, how to run them, and the gate procedure for kernel changes (phase 2).

Verified on this machine 2026-12-20: Windows, Python 3.13 (numpy 2.5.1, pyopencl), OpenCL device Intel(R) HD
Graphics 630, Zig 0.14.1 (`toolchain/zig`), OpenOrbis PS4Toolchain (`toolchain/OpenOrbis`), branch `coding-ready`
at `76f6402` (the phase-2 kernel edits are committed; the table below was measured with them in the tree).

## Running

```
python pc/test_local.py                  # the quick set of every layer (a few minutes)
python pc/test_local.py --full           # everything feasible (the slow kernel and numpy tests included)
python pc/test_local.py --layer=api      # only some layers: api, kernels, emu, host, compile (comma-separated)
python pc/test_local.py --verbose        # each test's output as it runs
```

Exit status is 1 if any test FAILs; SKIPs (missing pyopencl/device/export) are not failures. The runner needs
only the standard library; the tests themselves need numpy, and pyopencl for the kernels layer. It uses the
interpreter running it (`sys.executable`) and the toolchain in `toolchain/` (or `GARLIC_TOOLCHAIN`).

Requirements per layer:

| Layer | Needs |
|---|---|
| api | zig (builds the API host server and the C host tests) |
| kernels | pyopencl + an OpenCL device (the tests SKIP gracefully without them) |
| emu | zig (compiles the kernels to assembly with `zig clang -target amdgcn`); the emulator itself is pure Python |
| host | zig (the C host tests); the Python ones need numpy |
| compile | zig + the OpenOrbis headers (`toolchain/OpenOrbis/PS4Toolchain/include`) |

## What each layer covers

- **api** — the real HTTP/API layer: the console's `chat/api.c` + `api_proto.c` + `api_run.inc` built as a Windows
  program (the build line in `tests/api_host/server.c`, against `tests/api_host/host.c`'s stand-ins for the
  console's calls) and driven by `tests/api_host/test.py` over a real socket on 127.0.0.1:18080: endpoints, the
  API key, CORS, streaming (SSE), tools and tool_choice, agent-style requests, limits, thinking, long replies,
  busy/queue-full, client disconnects, the dual-model refusal. Plus the C host tests of the protocol
  (`tests/api_proto_test.c`) and of the job logic (`tests/api_run_test.c`, as the 9B and with `-DGARLIC_27B`),
  with allocation-failure injection.
- **kernels** — the GPU kernels on this PC's OpenCL device against float64 NumPy references:
  `tests/attn_tq_test.py` (the attention over the TurboQuant cache: every kernel version, the 3-bit/2-bit caches,
  the windowed ring kernels, the cache writers), `tests/attn64_9b_test.py` (the 9B at 64K, `TQ_BLOCKS 8`,
  `--full` only), `pc/tern_pc_test.py` (the 27B's ternary kernels: lookup tables, SWAR, twins, `had_q8`),
  `pc/t1_test.py` (the 27B's coarse lm_head kernels — bit planes, scores, top-k, select — on the device and in the
  emulator). Kernels wider than the device's work-group limit are compiled, not run (the HD 630's limit is 256
  threads; the w8/w16 variants are skipped that way).
- **emu** — the console's own GPU code in `pc/gcn_emu.py` (wave64, EXEC masks, local memory, barriers, loads that
  land only at their `s_waitcnt`) against numpy: `pc/tern_emu_test.py` runs the 27B's kernels as compiled for
  gfx701 (assembly from `pc/tern_isa.py`), `tests/q27_emu_test.py` the 27B's DeltaNet/convolution/ternary kernels
  from `shaders/q27.cl`, and `tests/ref27_synthetic_test.py` the converter + engine arithmetic end to end on a
  small synthetic 27B-shaped model (4 layers, GQA, ternary rotated weights) — no GPU involved.
- **host** — everything else that runs here: the C host tests of the engine's files (tokenizer with the app's own
  `chat/assets/tokenizer.bin`, models folder, Neo-mode memory numbers, conversation on disk, dual-try and
  ext-try markers, engine_conv, engine_t27, ext_mem, spec27 cycles, SWAR dispatch groups against
  `chat/assets_9b/kernels.bin`, ASR lend arithmetic against the real `model.idx` files, load_index's page-guard
  checks, ext9's weight spreading, ui_mem's allocation-failure behaviour) and the Python ones (checkpoint,
  gguf_read's HTTP source against a local server, convert_stream's FTP path against a local server, model27_idx,
  variant27 and spec27_same in `--full`, mtp_head skipped without the ~135 MB export or with `GARLIC_MTP_REF`).
  `ext_load_test` is compiled but not run: it needs a converted 27B file with its extension, which the repository
  does not carry.
- **compile** — the build matrix: `chat/engine.c`, `chat/main.c`, `chat/api.c`, `chat/api_proto.c` compiled
  (`-c` only) with `build.py`'s CFLAGS (the console's target, the OpenOrbis headers) and `build_chat.py`'s
  defines, for the default 9B, `-DGARLIC_CODING` and `-DGARLIC_27B` (lean). An integrity check that the
  committed tree builds in every flavor; it does not link, sign or package.

## Results on this machine (2026-12-20)

| Test | Result |
|---|---|
| api: server build | PASS (after the harness fix below) |
| api: test.py | PASS — 122 checks, 0 failed |
| api: api_proto_test | PASS — 169 checks |
| api: api_run_test (9B) | PASS — 605 checks (after the harness fix below) |
| api: api_run27_test (-DGARLIC_27B) | PASS — 561 checks |
| kernels: attn_tq_test.py (full) | PASS — 542/542; worst relative error new 1.73e-05, old 2.57e-05 |
| kernels: attn64_9b_test.py | 276/277 — 1 FAIL: "long-context kernels no further from the reference than the old ones", rows 2 pos 8191 (new ~9.1-9.3e-06 vs 3×old 8.1e-06). **PRE-EXISTING, not a phase-2 regression**: an A/B on a detached `af36283` worktree (before phase 2) gave byte-identical logs — the same FAIL, the same errors — and it reproduces unchanged on the committed tree. The absolute error stays far under TOL 5e-5; it is a borderline 3×-rule deviation of the long-context path at that one position, documented as known |
| kernels: tern_pc_test.py (--quick) | PASS — 0 failures (w8/w16 variants compiled only: device limit 256) |
| kernels: t1_test.py | PASS — 25 checks, 0 failures (the w8 PC case compiled only: device limit 256) |
| emu: tern_isa.py (assembly) | PASS |
| emu: tern_emu_test.py | PASS — 0 failures |
| emu: q27_emu_test.py | PASS — 59/59 |
| emu: ref27_synthetic_test.py | PASS |
| host: all C tests (16) | PASS — tokenizer 21, models, neo 39, conv_disk 3200, dual_try 32, engine_conv 85, engine_t27 2222, ext_mem 691, ext_try 42, spec27 60, swar_groups 72, asr_lend 4017, load_index, ext9 4321, ui_mem 282 checks; ext_load compiled |
| host: checkpoint / gguf_read / convert_stream / model27_idx | PASS |
| host: variant27_test, spec27_same_test (--full) | PASS |
| host: mtp_head_test | SKIP — needs the MTP export (~135 MB, not in the repository) |
| compile: 4 files × 3 flavors | PASS — 12/12 |

## Environmental fixes made (test files only — reported per the task rules)

1. `tests/api_host/server.c` (after `engine_reset`, ~line 120): added the `API_SCRATCH` / `API_SCRATCH_OK()`
   stand-in definitions, mirroring main.c's non-coding side. Phase 1 introduced them into `chat/api_run.inc`;
   main.c defines them, the PC host harness did not, so the server did not build at all.
2. `tests/api_run_test.c` (before the `api_proto.c`/`api_run.inc` includes, ~line 391): the same stand-ins. The
   default build failed the same way; the `-DGARLIC_27B` build compiled without them (that path is out).
3. `pc/tern_pc_test.py` (`twin_case`, ~line 251): skip the twin comparison when the engine's w8 reference kernel
   needs more threads than the device's work-group limit (prints a skip line, like the existing top-level
   filter). On this device (Intel HD 630, limit 256) the w8 twin reference (512 threads) crashed the whole test
   with `INVALID_WORK_GROUP_SIZE`; the test was written for devices with a 1024 limit. No behaviour change on
   such devices.
4. `pc/t1_test.py` (main, ~line 162): the same guard for its `t1_mv_p8_w8` case (512 threads): skipped with a
   line on devices under that limit instead of crashing. The emulator part is unaffected (its cases are w4).
5. Invocation, not code: `ext9_test` expects its scratch folder (`build/ext9_scratch`) to exist — the runner
   creates it. (Its 16 first-run failures were all this.)

## What this cannot cover — the console list

- **Real GPU timing and occupancy.** The HD 630 is not the PS4's Bonaire-class GPU; `pc/gcn_emu.py` models the
  kernels' correctness (wave64, EXEC masks, `s_waitcnt`, LDS) but no timings, and no occupancy on real hardware.
  VGPR/SGPR/LDS per kernel can be approximated on the PC (compile with `zig clang -target amdgcn`, as
  `pc/tern_isa.py` does for the 27B), but the phase-2 occupancy claims (waves/CU) need `pc/console_attn.py`.
- **The kernels.bin / kernels64.bin GCN binary path as the console loads it.** `pc/export_kernels_9b.py` compiles
  the shaders here, but whether the console loads and runs the binaries (and the 64K gate in `chat/engine.c`)
  is console-only.
- **The UI, fonts, screens, input** — `ui_mem_test` covers allocation-failure behaviour on the PC only.
- **Voice / dictation assets and runtime behaviour** (S3Gen, TTS, Parakeet/Nemotron) — not run in any PC test.
- **FTP upload, PKG build/install/boot, eboot signing, `mem_param` relocation** — `build_chat.py --upload` and
  the whole package path need the console.
- **Real model weights and answer quality** — every PC test uses synthetic models or index-only data.
- **Real memory layout** (flexible/direct/extended, Neo-mode numbers): `neo_test` computes them, the console
  exercises them; the coding build's FLEX_MIB_CODING=128 watch item (PLAN phase 1) is console-only.
- **Phase-2 acceptance criteria**: tok/s at 1K/8K/14K/32K before/after, the A/B benchmark (`pc/bench_api.py`,
  `pc/console_attn.py kvtest/prof/exact`) — console-only.
- **Recorded-data analyses**: `pc/spec27_sim.py` (the 27B's draft-acceptance simulation) runs on the PC but needs
  the GID1 reply records (`/data/garlic_ids.txt`) from a console session.
- **Cross-dispatch races and L2 coherence** as they manifest on real GPU memory (the 1.21 fix's territory).

## The phase-2 kernel gate

Run the kernels tests before and after any edit of `shaders/attn_long*.h`, `shaders/attn_tq.h` or
`chat/engine_attn.inc`:

1. **Before** (baseline): `python pc/test_local.py --layer=kernels --full`. Record the pass counts and the worst
   relative errors printed at the end.
2. Edit the kernels.
3. **After**: the same command. The gate is the tests' own tolerances — not bit equality (the kernels sum in
   float; the tests compare against a float64 reference of the same quantized cache):
   - `attn_tq_test.py`: every kernel within 2e-5 (relative) of the reference; each new kernel no further from
     the reference than the old ones (`e_new <= max(3·e_old, 2e-6)`); the windowed kernels and the cache writers
     within their own bounds; all outputs finite.
   - `attn64_9b_test.py`: TOL = 5e-5, the same 3× rule, and the plan fits the parts' slots (≤ MAXB parts,
     ≤ 256 chunks) at 72 and 144 waves.
4. **Alongside**: `python pc/test_local.py --layer=compile` (`chat/engine.c` includes `engine_attn.inc`, so a
   syntax or define error shows in all three flavors) and `--layer=host` (spec27/swar_groups/engine_t27 exercise
   the engine-side dispatch logic against stubs).
5. **Resources**: read VGPR/SGPR/LDS by compiling the kernels with the amdgcn target on the PC (the phase-2
   notes measured this way with zig 0.14.1 clang on `shaders/chat_lab.cl`); confirm occupancy on the console
   (`pc/console_attn.py`, when available).
6. **Mid-edit caveat**: while a file is actively being edited, a kernels failure whose error points into it is
   marked "suspected mid-edit" and rerun once the edits land. Resolved example (2026-12-20): the one `attn64_9b`
   failure (rows 2, pos 8191, the 3× rule at 64K) was A/B'd on a detached `af36283` worktree — byte-identical
   logs — so it pre-dates phase 2 and is not a regression; it reproduces unchanged on the committed tree and is
   documented as a known borderline deviation (the absolute error stays under TOL).