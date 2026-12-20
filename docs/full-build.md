# Reproducing the all-in-one builds (packages with the weights inside)

`build_chat.py --full` bakes the model weights into the PKG: every file the flavor lists in
`models/` is hard-linked into the package's `models/` folder (build_chat.py:335-338), and the app
looks there first (`/app0/models`, chat/engine.c weights_locate) before `/data`. This is the
reproducible recipe — run end to end on this PC on 2026-12-20; only the console steps are pending
(no console access then; the checklist lives in RESUME.md).

## 1. What each flavor needs in `models/`

| Build | Command | Files in `models/` (exact names) |
|---|---|---|
| coding | `python build_chat.py --coding --full` | `qwen3.5-9b-q4s.bin` (4 641 752 088 B) + `qwen3.5-9b-mtp.bin` (212 420 608 B) |
| kimi | `python build_chat.py --kimi --full` | the same two — `--kimi` IS the coding build (build_chat.py:87), its own title only |
| default | `python build_chat.py --full` | the two above **plus** `parakeet-v3-q4i.bin`, `nemotron-3.5-asr-q4i.bin`, `chatterbox-t3.bin`, `chatterbox-s3gen-mf.bin` (sizes in the README's model-files table; build_chat.py:115) |

The names are the ones the shipped `model.idx`/`mtp.idx` give. A missing file is a
`FileNotFoundError` from the hard link (build_chat.py:338), not a friendly message — check the names
and the byte sizes before building. The hard links mean the weights are not copied a second time on
disk, but `models/` and `build/` must be on the same volume.

## 2. Getting the weights

**Route A — the stock model (default/coding/kimi over the stock weights).** The Hugging Face repo
[garlic-llm/garlic-llm-ps4](https://huggingface.co/garlic-llm/garlic-llm-ps4) hosts **whole packages
only** (checked via its API on 2026-12-20: the 9B/27B/dual `.pkg` files, no individual `.bin`s). So:

1. Download the 9B package (~6 GB), e.g. from
   `https://huggingface.co/garlic-llm/garlic-llm-ps4/resolve/main/Garlic-LLM-9B-1.23.pkg`.
2. Extract it with OpenOrbis' PkgTool — `pkg_extract`, **not** `pkg_listentries`/`pkg_extractentry`
   (those expose only the ~1 MB of package metadata; the multi-GB weights live in the inner PFS).
   From the repo root, in PowerShell:

   ```powershell
   $env:DOTNET_ROLL_FORWARD="Major"; $env:DOTNET_SYSTEM_GLOBALIZATION_INVARIANT="1"
   $env:OO_PS4_TOOLCHAIN="$PWD\toolchain\OpenOrbis\PS4Toolchain"
   toolchain\dotnet\dotnet.exe toolchain\OpenOrbis\PS4Toolchain\bin\windows\PkgTool.Core.dll pkg_extract <input.pkg> <output_directory>
   ```

   (the same env build.py sets for every PkgTool call, build.py:35-46; the tool's usage is
   `pkg_extract [--verbose] [--passcode <...>] [--xts_tweak <...>] [--xts_data <...>] <input.pkg> <output_directory>`).
3. Copy the files of section 1 from the extracted tree into `models/`. The output mirrors the package
   paths — the weights sit under its `models/` folder; if a package's layout differs, search the
   output directory for the `.bin` files by name and size.

The model format did not change between the 1.22 and 1.23 packages (the upstream diff touches neither
the convert scripts nor `chat/assets_9b`), and the sizes above are the measured ones from the
extraction. Console verification of the extracted weights is still pending (RESUME.md).

**Route B — a fine-tuned model (the Kimi PKG).** `docs/finetune-9b.md`: checkpoint check → Modal
convert → `pc/convert_9b_q4s.py`, with the output under the stock names in `models/` (identical
shapes → the same `qwen3.5-9b-q4s.bin` size, 4 641 752 088 B), then `python build_chat.py --kimi --full`.
Ship the checkpoint's own MTP head when it has one (`mtp.*` — the candidate does): the built-in head's
draft table holds the stock embedding rows, which serve the main model's embedding reads (section 3
item 5 of that document).

## 3. Building — and the filename collision

```
python build_chat.py --coding --full     # or: --kimi --full, or: --full
```

The output is `build/chat/<CONTENT_ID>.pkg` (build_chat.py:369) — **the same filename as the slim
build of that title**: `IV0000-PSAI00003_00-PS4LOCALAICHAT03.pkg` for coding, `...PSAI00004...04`
for kimi, `...PSAI00001...01` for the default (CONTENT_ID, build_chat.py:133). So:

1. Build `--full` first and **copy the PKG out to its own name** before anything else touches
   `build/chat/` (2026-12-20: `build/Garlic-LLM-coding-full.pkg`).
2. Rebuild the slim PKG afterwards if it is wanted too (`python build_chat.py --coding`).

`--upload` additionally copies the package to `/data/pkg/` on the console (PS4_IP, GoldHEN FTP).
Disk: source package (~6 GB) + extraction tree (~5.6 GB) + output package (~4.9-6 GB); delete the
source and the extraction tree when done — the weights stay in `models/`. The toolchain prerequisites
are the README's build-from-source ones (OpenOrbis, Zig 0.14.1, .NET, `third_party/sdefl`); no kernel
export is needed — `chat/assets_9b` is committed (zig 0.13.0 via `GARLIC_TOOLCHAIN` only when the
shaders change).

## 4. Verifying

- The build prints `built <path> <bytes>`. Measured on 2026-12-20 (stock weights, coding full):
  **4 898 488 320 B**. The default full is larger — the four voice weights (~1 GiB) join it.
- On the console (pending): `/data/ps4ai_log.txt` shows `weights: /app0/models/qwen3.5-9b-q4s.bin`
  (the package's copy, not /data), the coding lines ("coding mode…", "api: the state copy … MiB in
  flexible memory", "64K kernels: kernels64.bin"), and `GET /v1/models` reports `context_length`
  65536.

## 5. What was done on this PC (2026-12-20)

`Garlic-LLM-9B-1.22.pkg` downloaded from HF (6 025 445 376 B) → `pkg_extract` into
`build/model_extract` → the two weights copied to `models/` → `python build_chat.py --coding --full`
→ the PKG copied to `build/Garlic-LLM-coding-full.pkg` (4 898 488 320 B) → the coding slim and the
default update PKG rebuilt (`build/chat/IV0000-PSAI00003_00-PS4LOCALAICHAT03.pkg` 40 304 640 B,
`build/chat/IV0000-PSAI00001_00-PS4LOCALAICHAT01.pkg` 47 906 816 B). The Kimi full PKG awaits its
Modal convert (docs/finetune-9b.md); everything else above re-runs from these steps.
