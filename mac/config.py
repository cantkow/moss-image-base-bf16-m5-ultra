"""Settings: recipe.toml defaults, local.toml overrides for one Mac, then upper-case environment variables."""

import os
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    checkpoint: str = "sft"
    base_repo: str = ""
    base_revision: str = ""
    base_dir: str = ""
    sft_repo: str = ""
    sft_revision: str = ""
    sft_dir: str = ""
    tensorfold_repo: str = "https://github.com/BobClawblaw/TensorFold.git"
    tensorfold_branch: str = "feat/moss-image-metal-serve"
    tensorfold_sha: str = ""
    tensorfold_src: str = ""
    zig: str = "zig"
    zig_cpu: str = "native"
    binary: str = ""
    server_binary: str = ""
    tf_cache: str = "~/.cache/moss-image"
    python: str = "python3"
    host: str = "0.0.0.0"
    port: int = 8899
    served_name: str = ""
    lora_dir: str = ""
    lora_cache_mib: int = 4096
    offload_encoder: bool = True
    idle_unload_s: int = 300
    api_key_file: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 50
    seed: int = 42
    guidance: float = 3.0
    sampler: str = "euler"
    teacache: float = 0.0
    cfg_stop: float = 1.0
    negative: str = ""
    device: str = "mps"

    @staticmethod
    def path(p: str) -> Path:
        return Path(os.path.expanduser(p))

    def pick(self, what: str) -> str:
        """The chosen checkpoint's repo, revision or dir."""
        if self.checkpoint not in ("base", "sft"):
            raise SystemExit(f"checkpoint must be base or sft, not {self.checkpoint!r}")
        return getattr(self, f"{self.checkpoint}_{what}")

    @property
    def model_repo(self) -> str:
        return self.pick("repo")

    @property
    def model_revision(self) -> str:
        return self.pick("revision")

    @property
    def model(self) -> Path:
        return self.path(self.pick("dir"))

    @property
    def resolved_served_name(self) -> str:
        return self.served_name or f"moss-image-{self.checkpoint}"

    @property
    def cache(self) -> Path:
        return self.path(self.tf_cache)

    @property
    def worktree(self) -> Path:
        return self.cache / "engine" / self.tensorfold_sha[:12]

    @property
    def generate_bin(self) -> Path:
        """Standalone zero-Python native CLI binary (`tf-moss-image-generate`)."""
        if self.binary:
            return self.path(self.binary)
        return self.worktree / "zig-out" / "bin" / "tf-moss-image-generate"

    @property
    def server_bin(self) -> Path:
        """Resident HTTP server binary (`tensorfold-native`)."""
        if self.server_binary:
            return self.path(self.server_binary)
        return self.worktree / "zig-out" / "native" / "bin" / "tensorfold-native"

    @property
    def check_bin(self) -> Path:
        """Reference-comparison binary (`tf-moss-image`) used only by `check`."""
        return self.worktree / "zig-out" / "bin" / "tf-moss-image"

    @property
    def case_tool(self) -> Path:
        return self.worktree / "tools" / "zig" / "moss_image_case.py"

    @property
    def venv_python(self) -> Path:
        return self.cache / "venv" / "bin" / "python"

    @property
    def pid_file(self) -> Path:
        return self.cache / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.cache / "server.log"

    def serve_command(self) -> list[str]:
        cmd = [
            str(self.server_bin),
            "serve",
            str(self.model),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--name",
            self.resolved_served_name,
            "--no-update-check",
        ]
        if self.api_key_file:
            cmd += ["--api-key-file", str(self.path(self.api_key_file))]
        return cmd

    def serve_env(self) -> dict[str, str]:
        env: dict[str, str] = {"TF_LORA_CACHE_MIB": str(self.lora_cache_mib)}
        if self.lora_dir:
            env["TF_LORA_DIR"] = str(self.path(self.lora_dir))
        if self.offload_encoder:
            env["TF_MOSS_OFFLOAD_ENCODER"] = "1"
        if self.idle_unload_s > 0:
            env["TF_MOSS_IDLE_UNLOAD_S"] = str(self.idle_unload_s)
        if self.sampler != "euler":
            env["TF_MOSS_SAMPLER"] = self.sampler
        if self.teacache > 0:
            env["TF_MOSS_TEACACHE"] = str(self.teacache)
        if self.cfg_stop < 1.0:
            env["TF_MOSS_CFG_STOP"] = str(self.cfg_stop)
        return env


def load(root: Path = ROOT) -> Settings:
    values: dict = {}
    for name in ("recipe.toml", "local.toml"):
        f = root / name
        if f.is_file():
            for section in tomllib.loads(f.read_text()).values():
                values.update(section)
    s = Settings()
    for f in fields(Settings):
        if f.name in values:
            setattr(s, f.name, values[f.name])
        elif f.name == "base_dir" and "model_dir" in values:
            s.base_dir = values["model_dir"]
        env = os.environ.get(f.name.upper())
        if env is not None:
            cur = getattr(s, f.name)
            if isinstance(cur, bool):
                setattr(s, f.name, env.lower() in ("1", "true", "yes", "on"))
            else:
                setattr(s, f.name, type(cur)(env))
    return s
