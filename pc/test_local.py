"""The repository's tests that run on this PC, with no console: one command, a compact table, exit 1 on any FAIL.

    python pc/test_local.py                 the quick set of every layer (a few minutes)
    python pc/test_local.py --full          everything feasible (the slow kernel and numpy tests included)
    python pc/test_local.py --layer=api     only some layers: api, kernels, emu, host, compile (comma-separated)
    python pc/test_local.py --verbose       show each test's last lines as it runs (otherwise only a FAIL's and the
                                            skip reasons)

What each layer runs (the commands, as documented in the tests' own headers):

  api      the real HTTP/API layer on the PC. Builds the console's API as a Windows program with the build line in
           tests/api_host/server.c (zig cc ... -lws2_32 -o build/api_server.exe), then tests/api_host/test.py, the
           OpenAI-compatible clients over a socket on 127.0.0.1:18080. Plus the API's C host tests:
           tests/api_proto_test.c (the protocol), tests/api_run_test.c (the job logic, as the 9B and with
           -DGARLIC_27B), each with the build line in its header (zig cc ... -fsanitize=undefined ... on Windows).
  kernels  the GPU kernels on this PC's OpenCL device, against float64 NumPy references: tests/attn_tq_test.py
           (the attention over the TurboQuant cache, every version and the windowed ones; --quick in quick mode),
           tests/attn64_9b_test.py (the 9B at 64K, TQ_BLOCKS 8; --full only, it is the slow one), pc/tern_pc_test.py
           (the 27B's ternary kernels; --quick in quick mode), pc/t1_test.py (the 27B's coarse lm_head kernels, on
           the device and in the emulator). They print SKIP and pass when pyopencl or a device is
           missing; variants wider than the device's work-group limit are compiled only.
  emu      the console's own GPU code in pc/gcn_emu.py (wave64, EXEC masks, s_waitcnt) against NumPy: pc/tern_isa.py
           compiles shaders/tern_test.cl to build/tern/tern_test.s (zig clang, amdgcn), pc/tern_emu_test.py runs the
           binary's kernels, tests/q27_emu_test.py the 27B's kernels (shaders/q27.cl through the same clang), and
           tests/ref27_synthetic_test.py the converter and the engine's arithmetic end to end on a small synthetic
           model. No GPU needed -- the emulator is pure Python.
  host     everything else that runs here: the C host tests of the engine's files (tokenizer, models, neo, conv_disk,
           dual_try, engine_conv, engine_t27, ext_mem, ext_try, spec27, swar_groups with chat/assets_9b/kernels.bin,
           asr_lend, load_index, ext9 with chat/assets_9b, ui_mem; ext_load_test is compiled but not run -- it needs
           a converted 27B file the repository does not carry), and the Python ones (checkpoint, gguf_read,
           convert_stream, model27_idx; variant27 and spec27_same in --full only; mtp_head skipped without the
           ~135 MB export, or run with GARLIC_MTP_REF=FOLDER). Each runs from the repository's root with the build
           line in its header; the folders they write are under build/.
  compile  the build matrix: chat/engine.c, chat/main.c, chat/api.c, chat/api_proto.c compiled (only, -c) with
           build.py's CFLAGS (the console's target and the OpenOrbis headers) and build_chat.py's defines, for the
           default 9B, -DGARLIC_CODING and -DGARLIC_27B (lean, as the 27B build). An integrity check that the
           committed tree builds; it does not link or package.

What it cannot cover (see docs/testing.md): the console itself -- real GPU timings and occupancy, the kernels.bin
and kernels64.bin GCN binaries as the console loads them, the UI, voice, dictation, the FTP upload, and the model
weights' behavior (the tests use synthetic or index-only data).

Standard library only; the tests themselves need numpy, and pyopencl for the kernels layer. Needs the toolchain in
toolchain/ (or GARLIC_TOOLCHAIN): zig for the api/host/compile layers and the emu layer's assembly, the OpenOrbis
headers for the compile layer.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import build  # noqa: E402  (the toolchain paths and the console's CFLAGS; no side effects on import)

ZIG = build.ZIG
BUILD = ROOT / "build"

QUICK = "--full" not in sys.argv
VERBOSE = "--verbose" in sys.argv
LAYERS = None
for arg in sys.argv:
    if arg.startswith("--layer="):
        LAYERS = (LAYERS or set()) | {x for x in arg[len("--layer="):].split(",") if x}
if LAYERS is not None:
    unknown = LAYERS - {"api", "kernels", "emu", "host", "compile"}
    if unknown:
        sys.exit(f"unknown layer(s): {', '.join(sorted(unknown))} (api, kernels, emu, host, compile)")

results = []   # (layer, name, status, seconds, reason)
reason_lines = []   # the failing/skipping test's last output lines, printed under a FAIL


def record(layer, name, status, seconds, reason=""):
    results.append((layer, name, status, seconds, reason))
    mark = {"PASS": "ok  ", "FAIL": "FAIL", "SKIP": "skip"}[status]
    line = f"{mark} {layer:<8} {name:<20} {seconds:6.1f}s"
    if reason:
        line += f"  {reason}"
    print(line, flush=True)
    if status == "FAIL" and not VERBOSE:
        for ln in reason_lines:
            print("     | " + ln, flush=True)


def have_zig():
    return ZIG.exists()


def run(cmd, timeout, cwd=ROOT):
    """Run cmd (a list); (exit code, output lines). Exit 124 on timeout."""
    try:
        p = subprocess.run([str(c) for c in cmd], cwd=str(cwd), env=build.ENV, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        return p.returncode, p.stdout.decode("utf-8", "replace").splitlines()
    except subprocess.TimeoutExpired as ex:
        out = (ex.stdout or b"").decode("utf-8", "replace").splitlines()
        return 124, out + [f"TIMEOUT after {timeout} s"]


def classify(out, code):
    """PASS / FAIL / SKIP. A test SKIPs by printing its reason as its first line ("SKIP: ..." or "...: skipped");
    per-variant 'skip' lines inside a passing run (tern_pc's work-group filter) do not make the test a SKIP."""
    if code == 0:
        first = next((ln.strip() for ln in out if ln.strip()), "")
        if first.upper().startswith("SKIP") or ": skipped" in first:
            return "SKIP", first
        return "PASS", ""
    return "FAIL", ""


def tail(out, n=3):
    lines = [ln.strip() for ln in out if ln.strip()]
    return " | ".join(lines[-n:])[:160]


def py_test(script, args=(), timeout=600):
    """Run a Python test with this interpreter from the repository's root; (status, reason)."""
    global reason_lines
    code, out = run([sys.executable, script, *args], timeout)
    status, reason = classify(out, code)
    reason_lines = out[-4:]
    return status, reason or tail(out, 2)


def zig_build(flags, out, timeout=300):
    """Compile with the documented flags; (status, reason)."""
    global reason_lines
    if not have_zig():
        return "SKIP", f"zig not found at {ZIG}"
    BUILD.mkdir(exist_ok=True)
    code, out_lines = run([ZIG, "cc", *flags, "-o", out], timeout)
    reason_lines = out_lines[-4:]
    if code != 0:
        return "FAIL", "build: " + tail(out_lines)
    return "PASS", ""


def c_test(flags, exe, args, timeout=300):
    """Build a C host test with its documented flags and run it; (status, reason). args None: build only."""
    status, reason = zig_build(flags, exe)
    if status != "PASS" or args is None:
        return status, reason
    global reason_lines
    code, out = run([ROOT / exe] + args, timeout)
    status, reason = classify(out, code)
    reason_lines = out[-4:]
    return status, reason or tail(out, 2)


def step(layer, name, fn):
    """Run fn() -> (status, reason); record it with its time."""
    t0 = time.time()
    try:
        status, reason = fn()
    except Exception as ex:
        status, reason = "FAIL", f"{type(ex).__name__}: {ex}"
    record(layer, name, status, time.time() - t0, reason)
    return status


# ---- api ---------------------------------------------------------------------------------------------------------------
# The build line is tests/api_host/server.c's header; test.py starts the server itself on 127.0.0.1:18080.

def api_layer():
    if not have_zig():
        return "SKIP", f"zig not found at {ZIG}"
    s = step("api", "server_build", lambda: zig_build(
        ["-std=gnu99", "-Wall", "-Wextra", "-g", "-DAPI_PORT=18080", "-I", "tests/api_host", "-I", "chat",
         "tests/api_host/server.c", "chat/api.c", "chat/api_proto.c", "chat/tokenizer.c", "chat/conv_disk.c",
         "tests/api_host/host.c", "-lws2_32"], "build/api_server.exe"))
    if s == "PASS":
        step("api", "api_host_test",
             lambda: py_test("tests/api_host/test.py", ["build/api_server.exe"], 600))
    else:
        record("api", "api_host_test", "SKIP", 0.0, "the server does not build")
    # the API's C host tests, each with the build line in its own header
    step("api", "api_proto_test", lambda: c_test(
        ["-std=c99", "-Wall", "-Wextra", "-g", "-fsanitize=undefined", "-I", "chat",
         "tests/api_proto_test.c", "chat/api_proto.c"], "build/api_proto_test.exe", []))
    step("api", "api_run_test", lambda: c_test(
        ["-std=gnu99", "-Wall", "-Wextra", "-g", "-fsanitize=undefined", "-I", "chat",
         "tests/api_run_test.c"], "build/api_run_test.exe", []))
    step("api", "api_run27_test", lambda: c_test(
        ["-std=gnu99", "-Wall", "-Wextra", "-g", "-fsanitize=undefined", "-DGARLIC_27B", "-I", "chat",
         "tests/api_run_test.c"], "build/api_run27_test.exe", []))
    return None, ""


# ---- kernels -------------------------------------------------------------------------------------------------------------
# The tests build the shaders' OpenCL programs against a float64 NumPy reference; they SKIP without pyopencl or a
# device. A failure inside shaders/attn_long*.h or chat/engine_attn.inc while phase 2 edits them is suspected
# mid-edit: rerun after phase 2 (docs/testing.md).

def kernels_layer():
    try:
        import pyopencl  # noqa: F401
    except ImportError:
        return "SKIP", "pyopencl is not installed"
    quick = ["--quick"] if QUICK else []
    step("kernels", "attn_tq", lambda: py_test("tests/attn_tq_test.py", quick, 900 if QUICK else 2400))
    if not QUICK:
        step("kernels", "attn64_9b", lambda: py_test("tests/attn64_9b_test.py", timeout=2400))
    step("kernels", "tern_pc", lambda: py_test("pc/tern_pc_test.py", quick, 1500 if QUICK else 3000))
    # t1_test's emulator part reads the assembly tern_isa.py writes: make it if the emu layer has not run yet
    if not (BUILD / "tern" / "tern_test.s").exists() and have_zig():
        py_test("pc/tern_isa.py", timeout=600)
    step("kernels", "t1", lambda: py_test("pc/t1_test.py", timeout=1200))
    return None, ""


# ---- emu ---------------------------------------------------------------------------------------------------------------

def emu_layer():
    if not have_zig():
        return "SKIP", f"zig not found at {ZIG} (the emu layer compiles the kernels to assembly with it)"
    # pc/tern_emu_test.py runs the assembly tern_isa.py writes to build/tern/tern_test.s
    step("emu", "tern_asm", lambda: py_test("pc/tern_isa.py", timeout=600))
    step("emu", "tern_emu", lambda: py_test("pc/tern_emu_test.py", timeout=900))
    step("emu", "q27_emu", lambda: py_test("tests/q27_emu_test.py", timeout=900))
    step("emu", "ref27_synthetic", lambda: py_test("tests/ref27_synthetic_test.py", timeout=1200))
    return None, ""


# ---- host --------------------------------------------------------------------------------------------------------------
# The C host tests with the build line in their headers; the Python ones. Folders they write go under build/.
# (name, flags, exe, run args or None for build-only, full_only)

HOST_C = [
    ("tokenizer_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/tokenizer_test.c"],
     "build/tokenizer_test.exe", ["chat/assets/tokenizer.bin"], False),
    ("models_test", ["-std=c99", "-Wall", "-Wextra", "-I", "chat", "tests/models_test.c", "chat/models.c"],
     "build/models_test.exe", ["build/models_test"], False),
    ("neo_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-I", "chat", "tests/neo_test.c"],
     "build/neo_test.exe", [], False),
    ("conv_disk_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-fsanitize=undefined", "-I", "chat",
                        "tests/conv_disk_test.c"], "build/conv_disk_test.exe", ["build"], False),
    ("dual_try_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/dual_try_test.c"],
     "build/dual_try_test.exe", ["build"], False),
    ("engine_conv_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-fsanitize=undefined", "-I", "chat",
                          "tests/engine_conv_test.c", "chat/conv_disk.c"], "build/engine_conv_test.exe", ["build"],
     False),
    ("engine_t27_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/engine_t27_test.c"],
     "build/engine_t27_test.exe", ["build"], False),
    ("ext_mem_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/ext_mem_test.c",
                      "chat/ext_mem.c"], "build/ext_mem_test.exe", [], False),
    ("ext_try_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/ext_try_test.c"],
     "build/ext_try_test.exe", ["build"], False),
    ("spec27_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/spec27_test.c"],
     "build/spec27_test.exe", [], False),
    ("swar_groups_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/swar_groups_test.c"],
     "build/swar_groups_test.exe", ["chat/assets_9b/kernels.bin"], False),
    ("asr_lend_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/asr_lend_test.c"],
     "build/asr_lend_test.exe",
     ["build/asr_lend", "chat/assets_27b/model.idx", "chat/assets/asr.idx", "chat/assets/asr_nm.idx"], False),
    ("load_index_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/load_index_test.c"],
     "build/load_index_test.exe",
     ["chat/assets_27b/model.idx", "chat/assets_9b/model.idx", "chat/assets_4b/model.idx"], False),
    ("ext9_test", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/ext9_test.c"],
     "build/ext9_test.exe", ["chat/assets_9b", "build/ext9_scratch"], False),
    ("ui_mem_test", ["-std=gnu99", "-I", "chat", "tests/ui_mem_test.c"], "build/ui_mem_test.exe", ["chat/assets"],
     False),
    # ext_load_test builds, but running it needs a converted 27B file with its extension (not in the repository;
    # tests/ref27_synthetic_test.py makes one only in a temporary folder): compiled here, not run.
    ("ext_load_build", ["-std=gnu99", "-Wall", "-Wextra", "-g", "-O1", "-I", "chat", "tests/ext_load_test.c"],
     "build/ext_load_test.exe", None, False),
]

# (name, script, timeout, full_only)
HOST_PY = [
    ("checkpoint_test", "tests/checkpoint_test.py", 600, False),
    ("gguf_read_test", "tests/gguf_read_test.py", 600, False),
    ("convert_stream_test", "tests/convert_stream_test.py", 600, False),
    ("model27_idx_test", "tests/model27_idx_test.py", 300, False),
    ("variant27_test", "tests/variant27_test.py", 1800, True),
    ("spec27_same_test", "tests/spec27_same_test.py", 3600, True),
]


def host_layer():
    if not have_zig():
        return "SKIP", f"zig not found at {ZIG}"
    (BUILD / "ext9_scratch").mkdir(parents=True, exist_ok=True)
    for name, flags, exe, args, full_only in HOST_C:
        if full_only and QUICK:
            continue
        step("host", name, lambda f=flags, e=exe, a=args: c_test(f, e, a))
    for name, script, timeout, full_only in HOST_PY:
        if full_only and QUICK:
            continue
        step("host", name, lambda s=script, t=timeout: py_test(s, timeout=t))
    # the MTP head test needs the export (~135 MB, not in the repository): skipped unless GARLIC_MTP_REF points to it
    folder = os.environ.get("GARLIC_MTP_REF", "")
    if folder and (Path(folder) / "mtp_ref.npz").exists():
        step("host", "mtp_head_test", lambda: py_test("tests/mtp_head_test.py", [folder], 1800))
    else:
        record("host", "mtp_head_test", "SKIP", 0.0,
               "needs the MTP export (~135 MB, not in the repository); set GARLIC_MTP_REF=FOLDER to run it")
    return None, ""


# ---- compile -----------------------------------------------------------------------------------------------------------
# build.py's CFLAGS (the console's target, the OpenOrbis headers, -c at the end) plus build_chat.py's include
# directories and per-flavor defines: the default 9B, the coding build, the 27B (lean, as --27b builds it).

FLAVORS = {
    "default": ["-DGARLIC_FLEX_MIB=448"],                                  # FLEX_MIB_9B
    "coding": ["-DGARLIC_CODING", "-DGARLIC_FLEX_MIB=128"],                # FLEX_MIB_CODING
    "27b": ["-DGARLIC_27B", "-DGARLIC_LEAN", "-DGARLIC_FLEX_MIB=64"],      # FLEX_MIB_27B, lean as --27b builds it
}
MATRIX = ["chat/engine.c", "chat/main.c", "chat/api.c", "chat/api_proto.c"]


def compile_layer():
    if not have_zig():
        return "SKIP", f"zig not found at {ZIG}"
    if not (build.OO / "include").is_dir():
        return "SKIP", f"the OpenOrbis headers are not at {build.OO / 'include'}"
    (BUILD / "matrix").mkdir(parents=True, exist_ok=True)
    for flavor, defines in FLAVORS.items():
        for src in MATRIX:
            stem = Path(src).stem
            obj = BUILD / "matrix" / f"{stem}_{flavor}.o"
            flags = [*build.CFLAGS, "-I", "chat/py", "-I", "chat/py/mp", *defines, src]
            step("compile", f"{stem}_{flavor}", lambda f=flags, o=obj: zig_build(f, o))
    return None, ""


# ---- main --------------------------------------------------------------------------------------------------------------

LAYERS_FN = {"api": api_layer, "kernels": kernels_layer, "emu": emu_layer, "host": host_layer,
             "compile": compile_layer}
ORDER = ["api", "kernels", "emu", "host", "compile"]


def main():
    print(f"garlic-llm local tests: {'FULL' if not QUICK else 'quick'}"
          + (f", layers: {','.join(l for l in ORDER if l in LAYERS)}" if LAYERS else ", all layers"))
    print(f"root: {ROOT}")
    print(f"zig: {ZIG}" + ("" if have_zig() else "  (MISSING)"))
    for layer in ORDER:
        if LAYERS and layer not in LAYERS:
            continue
        r = LAYERS_FN[layer]()
        if r and r[0] == "SKIP":
            record(layer, "(layer)", "SKIP", 0.0, r[1])
    print()
    n_pass = sum(1 for r in results if r[2] == "PASS")
    n_fail = sum(1 for r in results if r[2] == "FAIL")
    n_skip = sum(1 for r in results if r[2] == "SKIP")
    print(f"{n_pass} passed, {n_fail} failed, {n_skip} skipped")
    if n_fail:
        print("\nfailures:")
        for layer, name, status, secs, reason in results:
            if status == "FAIL":
                print(f"  {layer}/{name}: {reason}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())