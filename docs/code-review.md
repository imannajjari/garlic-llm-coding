# Garlic LLM — Code Review Rules

Operations doc for reviewing changes in this repo. Adapted from the **Wallex** project's review
rules (`GEMINI.md` sections 1–6, `docs/code-review-lessons-learned.md`) and slimmed for a
single-maintainer, no-CI, console-verified embedded C/OpenCL project. See "Adaptation notes" at the end.

Context this doc assumes: GPLv3 PS4 app, Qwen3.5-9B / Bonsai-27B / 4B on GCN via hand-written
OpenCL kernels (`shaders/`), MicroPython UI, OpenAI-compatible API (`chat/api*`), PC-side
converters and budget scripts (`pc/`), fake-PKG build tooling (`build_chat.py`, `build.py`).
There is no CI. Some PC tests exist (`tests/`, `pc/*_emu*`) but nothing runs them automatically;
the final gate is always a physical PS4 console (benchmarks, `/health`, `/v1/models`, real
OpenCode usage). Numerical reproducibility matters: kernel comments insist on "to the bit"
float operation orders (e.g. `shaders/attn_long.h:11`, `shaders/attn_long_body.h:62`).

---

## 0. Ground rules

1. **Reviews are read-only.** A review pass produces findings, not edits. Fixes are applied only
   after the user confirms, or as a separate explicitly requested step.
2. **The main session is the judge.** Every finding from a lens agent or reviewer session is
   verified against the diff before acceptance. Never forward an unchecked agent line to the
   user or into the code.
3. **Never push to another author's branch.** `origin` is the upstream repo
   (leonardo-alegria/garlic-llm): review of it is findings-only. Push only to the `coding`
   remote (the user's fork), and only when asked.
4. **Token discipline.** A fresh review subagent costs ~83–120k tokens regardless of model. Use
   agents only per the tiers in section 1. If agents alone move the 5-hour usage limit by 2
   points or more in one review, stop and tell the user.
5. **State what was run.** At the top of every review report: which PC tests / budget scripts /
   builds were actually executed, and what was not. "From reading" is a valid state — say so.

## 1. When to review — tiers

| Tier | What counts | Who reviews |
|---|---|---|
| **Small** | Docs, comments, log strings, UI text, PC scripts that change no numerics, no layout, no build flags | No agent. Author self-checks the section 3 checklist; main session spot-checks only if asked. |
| **Medium** | Behavior change inside one build flavor, API behavior, `.inc` logic, converter scripts, ≤ 3 files touched outside `shaders/` | Main session reviews against section 3. No agent by default. |
| **Large** | Any of: files under `shaders/`, `engine_attn.inc`, `engine_spec*.inc`, prefill paths (**kernel change**); anything touching allocation, `chat/mem/mem_param.c`, `FLEX_MIB`, KV-cache sizes, `pc/budget_*.py` (**memory-budget change**); a new/renamed build flag or `#ifdef` macro; changes spanning more than one build flavor or ~10 files | Up to **2 Haiku lens agents** (section 4) + main-session verification + console-test gate (section 3 item 9). |

Kernel change = anything that can change float operation order, GPU memory layout, or kernel
dispatch behavior. Memory-budget change = anything that moves a MiB. When in doubt: Large.

## 2. Severity and confidence

Severity — 4 tiers (Info findings from the Wallex scheme fold into Low or a commit note):

- **Critical** — weights/KV/state corruption, OOM in any shipped build, API output that breaks
  clients, kernel hang/deadlock, secrets or credentials inside the PKG.
- **High** — wrong numerics in a shipped flavor (bit-order broken without a gate), memory budget
  overcommitted, a build that produces a broken PKG, regression in a flavor that used to work.
- **Medium** — silent behavior change in a non-default flavor, stale measured numbers in
  comments, missing budget-script update, inconsistent defaults between build flags.
- **Low** — style, naming, comment wording, dead code in unshipped paths.

Confidence label, required on every finding:

- **Confirmed** — something was run (PC test, budget script, build, console output). Say what.
- **From reading** — derived from the code only. Do not present as proven.
- **Needs console test** — cannot be decided on PC (real IPC/bandwidth, tok/s, flush/acquire
  behavior, RAM headroom at boot, install/boot). Name the exact console check.

## 3. Checklist (this codebase)

1. **Numerical behavior.** Does the change preserve the "to the bit" operation orders the kernel
   comments promise (`attn_long.h`, `attn_long_body.h`, `engine_attn.inc:19`)? Any reassociation,
   new fp16 path, or changed summation order breaks reproducibility — it must be flag-gated and
   labeled a quality decision (like PLAN.md item 2.5), never silent. Kernel fixes must keep the
   measured flush/acquire/merge ordering correct (`engine_attn.inc:176-194`: a merge that reads
   chunks before the L2 write-back returns stale logits).
2. **#ifdef matrix.** Flavors: default 9B, `GARLIC_27B`, `GARLIC_4B`, `GARLIC_CODING`,
   `GARLIC_LEAN` (27B-only), `GARLIC_SPEC` (speculative path), plus `GARLIC_FLEX_MIB`. Does the
   change hold for **all** flavors that compile it? `--coding` is mutually exclusive with
   `--27b/--dual/--4b` (`build_chat.py:54`); `pyrun.c` is not even compiled under CODING. New
   features must be gated so the default 9B build is unchanged unless intended.
3. **GPU/RAM memory budget.** Any allocation change must update `pc/budget_9b.py` /
   `pc/budget_27b.py` (the line-by-line tables) and the measured numbers they quote (4654 MiB
   block, 4228 MiB measured at 32K, FLEX 448/64/128/112 per flavor in `build_chat.py`). Check
   `chat/mem/mem_param.c` stays consistent with the `--flex=` values. A diff that adds memory
   without a budget update is a High finding.
4. **KV cache / layout invariants.** TurboQuant cache sizing (264 MiB @32K / 528 MiB @64K),
   `part_seq/64` slot math and `nch <= 256` (`engine_attn.inc:111`), `SPREAD_GUARD/UNIT/MIN`
   (`engine_view.inc`), rows padded to multiples of 128. Changes to tile size (`ATT_BLOCK`),
   blocks count (`export_kernels_9b.py --blocks=8` → `kernels64.bin`) or cache layout must be
   checked against every one of these.
5. **.inc include-order pitfalls.** `.inc` files are included mid-file into a larger translation
   unit (`engine.c` includes 14 of them, lines 119–2355; `main.c` includes 5, lines 2096–2811).
   A new symbol in an `.inc` may depend on types/macros defined *earlier* in the including `.c`,
   and the same `.inc` can be compiled into two programs (dual build: `eboot.bin` +
   `eboot27.bin`). Check the include position and both compiles.
6. **Comments stay true.** This repo documents measured hardware numbers and rationale in
   comments (budget headers, `engine_attn.inc:16-20`, PLAN-derived numbers). A review must check
   that every comment touched by the diff still matches reality; if a measurement changed, the
   comment changes with it. A stale measured number is a Medium finding.
7. **Build script correctness.** `build_chat.py` flags (`--coding/--27b/--4b/--dual/--lean/
   --flex=/--full/--test/--upload`), TITLE_ID/SUFFIX uniqueness (PSAI00001/02/03/27/09/29/30),
   asset exclusion lists (`NOT_27B`, `NOT_CODING`) vs what the program still reads, `FULL_MODELS`
   lists, and the PKG body/hash constraint documented at `build_chat.py:124-135` (BODY_TARGET).
8. **API compatibility.** The OpenAI-compatible surface is a contract clients (OpenCode) rely on:
   `/v1/chat/completions` (streaming/SSE), `/v1/models` with `context_length` taken from the
   engine's `max_seq` (`api.h:43`, `api.c`), `/health`, dual-model listing. A change that alters
   a field, its type, or `context_length` without a client-visible reason is a High finding.
9. **Console-only items.** Anything about real tok/s, IPC/bandwidth, boot-time RAM headroom,
   flush behavior under load, or PKG install cannot be verified on PC. Mark it
   **Needs console test** and name the check: benchmark at 1K/8K/14K/32K before/after, `/health`,
   `/v1/models` (context_length), one real OpenCode session.
10. **Cheap PC checks that exist.** `tests/` has C unit tests and Python emulator tests
    (`attn_tq_test.py`, `q27_emu_test.py`, `ref27_synthetic_test.py`, …); `pc/budget_*.py` print
    the memory tables; `pc/convert_*.py` validate converter output. Run the ones related to the
    diff — there is no CI, so running them is a manual review step, and saying "not run" is fine.

## 4. Lens slices (Haiku agents, Large tier only)

At most **2 lenses per MR**, one agent per lens, launched together. Each agent receives the diff
plus its file list — never the whole repo. Hard cap in every prompt: report under 1200 words,
read nothing outside the diff + listed files, run nothing.

Prompt template (fill in lens and files):

> You are reviewing a diff of garlic-llm (C/OpenCL LLM runtime for a jailbroken PS4). Read only
> the diff below and the files listed. Do not explore the repository, do not run anything.
> Report each finding as: severity (Critical/High/Medium/Low), file:line, one-sentence claim,
> why it matters, confidence (From reading | Needs console test + name the check). Under 1200
> words. No preamble, no diff summary.

| Lens | Files | Focus |
|---|---|---|
| **numerics/kernels** | `shaders/attn_long.h`, `shaders/attn_long_body.h`, `shaders/attn_tq.h`, `shaders/prefill.h`, `chat/engine_attn.inc`, `chat/engine_spec.inc`, `chat/engine_spec27.inc` | float operation order, flush/acquire/merge correctness, fp16 vs fp32, lane/tile arithmetic, barrier counts |
| **memory/budget** | `chat/mem/mem_param.c`, `chat/engine_view.inc`, `chat/ext_mem_ps4.c`, `chat/gpu_blocks.h`, `pc/budget_9b.py`, `pc/budget_27b.py`, FLEX section of `build_chat.py` | every new/changed allocation vs the budget tables; FLEX_MIB consistency |
| **build/packaging** | `build_chat.py`, `build.py`, `chat/sce_sys/`, asset lists | flag combinations, TITLE_ID collisions, files excluded but still read (or read but excluded), PKG body/hash rule |
| **API/compat** | `chat/api.c`, `chat/api_proto.c`, `chat/api_run.inc`, `chat/api.h` | OpenAI-compatible fields, `context_length` vs `max_seq`, SSE streaming, dual-model listing, error shapes |

The main session verifies each lens finding against the diff before it counts (ground rule 2).

## 5. Review loop protocol

1. **Round 1:** main session does the tier decision and the section 3 checklist itself. Lens
   agents only for Large tier.
2. **Handoff file:** findings go to `REVIEW.md` in the repo root — date, tier, findings with
   severity + confidence, open questions, and the "needs console test" items with their named
   console checks. Later rounds read `REVIEW.md`, not the conversation.
3. **One reviewer session per task.** Later rounds reuse the same session; each follow-up carries
   only the hunks changed since the last round plus the open findings. Never a new session per
   round; archive it when the task ends.
4. **Verify before accepting.** The main session checks every finding against the diff, marks it
   accepted or rejected with a one-line reason, and only accepted findings drive code changes.
5. **Durable lessons** that will change future reviews are recorded in section 7 below.

## 6. Git and delivery (slimmed)

- Work on the task branch (`coding-ready` for the current plan), one commit per PLAN.md phase.
- Descriptive subjects in the existing history style ("Dual package: …", "PLAN in English");
  reference issue numbers like `(#43)` where relevant.
- Never commit `build/`, `__pycache__/`, or console captures.
- Push only to the `coding` remote, only when the user asks. Never to `origin`.

## 7. Lessons (this repo)

Add a lesson here only when it will change future reviews. Format:
`date — evidence (file, commit, measurement) — rule — how to apply — re-verify when …`.
Update an existing lesson instead of adding a near-duplicate.

*(none yet)*

---

## Adaptation notes

Adapted **from Wallex** (`GEMINI.md` sections 1–6 + `docs/code-review-lessons-learned.md`).

- **Kept:** the non-intrusive review rule (§1 of Wallex → ground rule 1); read-the-intent-first
  and real-diff workflow; severity + confidence labeling; checklist-driven review; the lessons
  discipline (evidence → rule → how to apply); "measure before you flag"; never push to
  another author's branch.
- **Slimmed:** Wallex's engineering pillars (SOLID, one-type-per-file, LOC limits, primary
  constructors) do not apply to embedded C/OpenCL and were dropped; the 5-tier severity folded
  Info into Low; Wallex's gh/PR flow (branch naming rules, PR template, author-identity checks)
  collapsed to section 6 because this is a single-maintainer fork workflow; the separate
  `code-review-lessons-learned.md` file became section 7 of this doc; the "run the test suite"
  requirement became "run the related PC tests if any, say what was not run" (no CI here).
- **Added for this codebase:** the tier→reviewer mapping bound to the global token policy
  (Haiku lens agents only, ≤ 2 per MR, hard word caps); the codebase-specific checklist
  (numerics "to the bit", #ifdef flavor matrix, memory-budget scripts, KV/layout invariants,
  .inc include-order, comment truthfulness, build/PKG correctness, API contract); the
  **Needs console test** confidence label for what only a physical PS4 can verify; and the
  REVIEW.md handoff with one-reviewer-per-task reuse.
