"""MOSS-Image (Base or SFT) on an M5 Mac: 100% native TensorFold Metal runtime (zero PyTorch required).

  python3 -m mac validate                  print resolved settings and commands (no downloads or GPU)
  python3 -m mac build [--check-tool]      build native tf-moss-image-generate and tensorfold-native (ReleaseFast)
  python3 -m mac up                        start resident POST /v1/images/generations server (SSE previews + LoRAs)
  python3 -m mac down                      stop the running server
  python3 -m mac status                    pins, paths, built binaries, and live server health
  python3 -m mac logs [-n N]               show recent server log lines
  python3 -m mac launchd                   generate a macOS launchd LaunchAgent plist under tf_cache
  python3 -m mac generate "PROMPT" [...]   generate one PNG natively via tf-moss-image-generate (zero Python/torch)
  python3 -m mac setup                     optional: torch/diffusers venv for `check` reference comparisons only
  python3 -m mac check PROMPT_FILE [...]   optional: compare native Metal output against publisher's torch pipeline
"""

import argparse
import json
import os
import signal
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from xml.sax.saxutils import escape

from .config import ROOT, Settings, load

# Only used by optional `setup` / `check` reference comparisons against the publisher's torch pipeline.
PACKAGES = [
    "torch==2.14.1",
    "diffusers==0.42.0",
    "transformers==5.21.0",
    "accelerate>=1.10",
    "safetensors>=0.6",
    "pillow>=10",
    "numpy",
]


def run(cmd: list, **kw) -> None:
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def tool(s: Settings, *args) -> list:
    return [s.venv_python, "-I", s.case_tool, *args]


def ensure_worktree(s: Settings) -> Path:
    if s.worktree.exists():
        return s.worktree
    s.worktree.parent.mkdir(parents=True, exist_ok=True)
    if s.tensorfold_src:
        src = s.path(s.tensorfold_src)
        run(["git", "-C", src, "worktree", "add", "--detach", s.worktree, s.tensorfold_sha])
    else:
        run(["git", "clone", "--branch", s.tensorfold_branch, s.tensorfold_repo, s.worktree])
        run(["git", "-C", s.worktree, "checkout", "--detach", s.tensorfold_sha])
    return s.worktree


def build(s: Settings, args) -> int:
    wt = ensure_worktree(s)
    zig = s.path(s.zig) if "/" in s.zig else s.zig
    targets = ["tf-moss-image-generate", "native"]
    if getattr(args, "check_tool", False):
        targets.append("tf-moss-image")
    run([zig, "build", *targets, "-Doptimize=ReleaseFast", f"-Dcpu={s.zig_cpu}"], cwd=wt)
    print(f"generate: {s.generate_bin}")
    print(f"server:   {s.server_bin}")
    return 0


def generate(s: Settings, args) -> int:
    missing = [
        what
        for what, p in (
            ("the model (hf download, see README)", s.model / "transformer" / "config.json"),
            ("tf-moss-image-generate (python3 -m mac build)", s.generate_bin),
        )
        if not p.exists()
    ]
    if missing:
        sys.exit("missing: " + "; ".join(missing))
    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        s.generate_bin,
        s.model / "transformer",
        "--prompt",
        args.prompt,
        "--width",
        str(args.width),
        "--height",
        str(args.height),
        "--steps",
        str(args.steps),
        "--seed",
        str(args.seed),
        "--guidance",
        str(args.guidance),
        "--sampler",
        args.sampler,
        "--teacache",
        str(args.teacache),
        "--cfg-stop",
        str(args.cfg_stop),
    ]
    if args.negative:
        cmd += ["--negative", args.negative]
    cmd.append(out)
    t0 = time.perf_counter()
    run(cmd)
    elapsed = time.perf_counter() - t0
    print(json.dumps({"image": str(out), "checkpoint": s.checkpoint, "total_s": round(elapsed, 2)}))
    return 0


def server_url(s: Settings) -> str:
    host = "127.0.0.1" if s.host in ("0.0.0.0", "::") else s.host
    return f"http://{host}:{s.port}"


def is_healthy(s: Settings, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(f"{server_url(s)}/health", timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def read_pid(s: Settings) -> int | None:
    if not s.pid_file.is_file():
        return None
    try:
        pid = int(s.pid_file.read_text().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None


def up(s: Settings, _args) -> int:
    if is_healthy(s):
        print(f"already running at {server_url(s)}/v1 ({s.resolved_served_name})")
        return 0
    missing = [
        what
        for what, p in (
            ("the model (hf download, see README)", s.model / "model_index.json"),
            ("tensorfold-native (python3 -m mac build)", s.server_bin),
        )
        if not p.exists()
    ]
    if missing:
        sys.exit("missing: " + "; ".join(missing))
    s.cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(s.serve_env())
    cmd = s.serve_command()
    with open(s.log_file, "ab") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    s.pid_file.write_text(f"{proc.pid}\n")
    for _ in range(120):
        if proc.poll() is not None:
            sys.exit(f"server exited with code {proc.returncode}; see {s.log_file}")
        if is_healthy(s):
            print(f"ready (pid {proc.pid}) at {server_url(s)}/v1  model={s.resolved_served_name}  log={s.log_file}")
            return 0
        time.sleep(0.5)
    sys.exit(f"timed out waiting for {server_url(s)}/health; see {s.log_file}")


def down(s: Settings, _args) -> int:
    pid = read_pid(s)
    if pid is None:
        print("not running")
        s.pid_file.unlink(missing_ok=True)
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.25)
    s.pid_file.unlink(missing_ok=True)
    print(f"stopped pid {pid}")
    return 0


def logs(s: Settings, args) -> int:
    if not s.log_file.is_file():
        print(f"no log file at {s.log_file}")
        return 0
    lines = s.log_file.read_text(errors="replace").splitlines()
    for line in lines[-args.lines :]:
        print(line)
    return 0


def launchd(s: Settings, args) -> int:
    host = args.host or s.host
    port = args.port or s.port
    label = f"com.tensorfold.moss-image"
    cmd_args = [
        str(s.server_bin),
        "serve",
        str(s.model),
        "--host",
        host,
        "--port",
        str(port),
        "--name",
        s.resolved_served_name,
        "--no-update-check",
    ]
    if s.api_key_file:
        cmd_args += ["--api-key-file", str(s.path(s.api_key_file))]
    env_dict = s.serve_env()
    env_xml = "\n".join(
        f"    <key>{escape(k)}</key><string>{escape(v)}</string>" for k, v in sorted(env_dict.items())
    )
    args_xml = "\n".join(f"    <string>{escape(a)}</string>" for a in cmd_args)
    plist = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>{label}</string>
  <key>ProgramArguments</key>
  <array>
{args_xml}
  </array>
  <key>EnvironmentVariables</key>
  <dict>
{env_xml}
  </dict>
  <key>WorkingDirectory</key><string>{escape(str(s.cache))}</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>{escape(str(s.log_file))}</string>
  <key>StandardErrorPath</key><string>{escape(str(s.log_file))}</string>
</dict>
</plist>
"""
    s.cache.mkdir(parents=True, exist_ok=True)
    out = s.cache / f"{label}.plist"
    out.write_text(plist)
    print(f"wrote {out}")
    print(f"install: cp {out} ~/Library/LaunchAgents/ && launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/{label}.plist")
    return 0


def validate(s: Settings, _args) -> int:
    summary = {
        "checkpoint": s.checkpoint,
        "model_repo": s.model_repo,
        "model_revision": s.model_revision,
        "model_dir": str(s.model),
        "tensorfold_repo": s.tensorfold_repo,
        "tensorfold_branch": s.tensorfold_branch,
        "tensorfold_sha": s.tensorfold_sha,
        "generate_bin": str(s.generate_bin),
        "serve_command": s.serve_command(),
        "serve_env": s.serve_env(),
    }
    print(json.dumps(summary, indent=2))
    return 0


def setup(s: Settings, _args) -> int:
    venv = s.cache / "venv"
    if not s.venv_python.exists():
        run([s.python, "-m", "venv", venv])
    run([s.venv_python, "-m", "pip", "install", "-q", *PACKAGES])
    return 0


def check(s: Settings, args) -> int:
    missing = [
        what
        for what, p in (
            ("the model (hf download, see README)", s.model / "transformer" / "config.json"),
            ("the venv (python3 -m mac setup)", s.venv_python),
            ("tf-moss-image (python3 -m mac build --check-tool)", s.check_bin),
            ("the case tool (python3 -m mac build --check-tool)", s.case_tool),
        )
        if not p.exists()
    ]
    if missing:
        sys.exit("missing: " + "; ".join(missing))
    name = Path(args.prompt_file).stem
    tag = "" if s.checkpoint == "base" else f"-{s.checkpoint}"
    out = (ROOT / "out" / f"check-{name}-{args.width}x{args.height}-{args.seed}{tag}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    size = ["--width", str(args.width), "--height", str(args.height)]
    run(tool(s, "case", s.model, out, "--prompt-file", Path(args.prompt_file).resolve(), "--seed", str(args.seed),
             "--steps", str(args.steps), "--device", s.device, *size))
    with open(out / "engine.log", "w") as log:
        run([s.check_bin, s.model / "transformer", out / "case.safetensors", out, "--prompt",
             Path(args.prompt_file).resolve()], stderr=log)
    run(tool(s, "decode", s.model, out / "latents.f32", out / "zig.png", "--device", s.device, *size))
    pairs = [("ours_vs_torch_bf16", "reference.png", "zig.png")]
    if args.exact:
        run(tool(s, "exact", s.model, out, "--steps", str(args.steps), "--device", s.device, "--fp32-encoder",
                 Path(args.prompt_file).resolve()))
        pairs += [("torch_bf16_vs_fp32", "exact_fp32_encoder.png", "reference.png"),
                  ("ours_vs_fp32", "exact_fp32_encoder.png", "zig.png")]
    summary = {}
    for key, a, b in pairs:
        got = subprocess.run([str(c) for c in tool(s, "compare", out / a, out / b)], check=True, capture_output=True,
                             text=True)
        summary[key] = json.loads(got.stdout)
    steps = json.loads((out / "run.json").read_text())["teacher_forced"]
    summary["worst_step_cosine"] = {k: min(x[f"{k}_bf16"]["cosine"] for x in steps) for k in ("prompt", "negative")}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))
    return 0


def status(s: Settings, _args) -> int:
    rows = {
        "model": s.model,
        "generate": s.generate_bin,
        "server": s.server_bin,
        "venv (opt)": s.venv_python,
    }
    print(f"{s.model_repo} @ {s.model_revision[:8]}, engine {s.tensorfold_sha[:12]} ({s.tensorfold_branch})")
    for what, p in rows.items():
        print(f"{what:11} {'ok ' if p.exists() else 'MISSING'} {p}")
    live = is_healthy(s)
    print(f"{'endpoint':11} {'UP ' if live else 'DOWN'} {server_url(s)}/v1 ({s.resolved_served_name})")
    return 0


def main() -> int:
    s = load()
    parser = argparse.ArgumentParser(
        prog="python3 -m mac",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate")
    p_build = sub.add_parser("build")
    p_build.add_argument("--check-tool", action="store_true", help="also build tf-moss-image for torch comparisons")
    sub.add_parser("up")
    sub.add_parser("down")
    sub.add_parser("status")
    p_logs = sub.add_parser("logs")
    p_logs.add_argument("-n", "--lines", type=int, default=40)
    p_launchd = sub.add_parser("launchd")
    p_launchd.add_argument("--host", default="")
    p_launchd.add_argument("--port", type=int, default=0)
    sub.add_parser("setup")
    for name in ("generate", "check"):
        p = sub.add_parser(name)
        if name == "generate":
            p.add_argument("prompt")
            p.add_argument("-o", "--out", default="moss-image.png")
            p.add_argument("--negative", default=s.negative)
            p.add_argument("--guidance", type=float, default=s.guidance)
            p.add_argument("--sampler", choices=("euler", "dpmpp_2m"), default=s.sampler)
            p.add_argument("--teacache", type=float, default=s.teacache)
            p.add_argument("--cfg-stop", type=float, default=s.cfg_stop)
        else:
            p.add_argument("prompt_file")
            p.add_argument("--exact", action="store_true", help="also run a float32 transformer reference (slow)")
        p.add_argument("--width", type=int, default=s.width)
        p.add_argument("--height", type=int, default=s.height)
        p.add_argument("--steps", type=int, default=s.steps)
        p.add_argument("--seed", type=int, default=s.seed)
    args = parser.parse_args()
    if args.cmd == "build" and shutil.which("git") is None:
        sys.exit("git is needed")
    handlers = {
        "validate": validate,
        "build": build,
        "up": up,
        "down": down,
        "status": status,
        "logs": logs,
        "launchd": launchd,
        "setup": setup,
        "generate": generate,
        "check": check,
    }
    return handlers[args.cmd](s, args)


if __name__ == "__main__":
    raise SystemExit(main())
