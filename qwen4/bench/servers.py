"""Server control: the eight test server configs, and how each one is started (design doc, sections 2 and 4).

Each config in ``CONFIGS`` is one runtime with one set of settings, such as ``omlx-dflash`` (oMLX 0.8.6rc1
with the DFlash2 drafter). ``launch_spec`` turns a config into the exact command, environment and files
that start it, without starting anything; the tests check those.

Settings every config shares (agreed 2026-12-12):
    Context window 131072 tokens, so 100K-token prompts fit.
    At most 4 requests at once on the server side (the tests never send more).
    Full-precision KV cache: Ollama's f16 is set explicitly; oMLX and MTPLX don't quantize it by default.
    A clean environment: only the variables listed here, so nothing in a shell or LaunchAgent changes a
    server's settings. ``HF_HUB_OFFLINE=1``, so no runtime downloads anything.
    Fresh prompt-cache folders inside the server's own working folder, deleted after its notebook.

Ports: oMLX and MTPLX on 8003, Ollama on 11435. Production uses 8002 (oMLX) and 11434 (Ollama.app), and is
never touched here.

Weights:
    oMLX      mlx-community/Qwen4-35B-A3B-oQ4e-mtp @ 1818a053e7, in omlx-085/models/. Both oMLX versions
              load the same folder.
    MTPLX     Qwen4-35B-A3B-MTPLX-Optimized-Speed, in mtplx-v3/models/.
    Ollama    qwen4:35b-a3b, from Ollama's own model store (~/.ollama/models).
    DFlash2   RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55, the copy in MTPLX's pack (block_drafter/). Both
              DFlash configs use this one folder.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

TRIAL = Path.home() / ".local/share/llm-serving-trial"
"""Where the runtimes and weights are installed on the Mac Studio."""

QWEN4 = Path(__file__).resolve().parents[1]
SERVERS_DIR = QWEN4 / "runs/v2/servers"
"""Each server start gets a working folder here: ``<config>/<UTC time>/``. Gitignored, under runs/."""

OMLX_MODEL = "Qwen4-35B-A3B-oQ4e-mtp"
OMLX_MODEL_DIR = TRIAL / "omlx-085/models" / OMLX_MODEL
MTPLX_MODEL_DIR = TRIAL / "mtplx-v3/models/Qwen4-35B-A3B-MTPLX-Optimized-Speed"
DRAFTER_DIR = MTPLX_MODEL_DIR / "block_drafter"
OLLAMA_BIN = Path("/Applications/Ollama.app/Contents/Resources/ollama")
"""Ollama 0.40.22, from Ollama.app. Homebrew's build is 0.40.21 (see CLEANUP.md for switching later)."""
OLLAMA_MODEL = "qwen4:35b-a3b"

CONTEXT_WINDOW = 131_072
MAX_REQUESTS = 4
PORT = 8003
OLLAMA_PORT = 11435
PRODUCTION_PORTS = {"production oMLX": 8002, "Ollama.app": 11434}
"""Ports production listens on. ``Server.start`` can require them to be quiet (see its docstring)."""

BASE_ENV = {
    "PATH": "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin",
    "HOME": str(Path.home()),
    "LANG": "en_US.UTF-8",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_OFFLINE": "1",
    "DEVELOPER_DIR": "/Applications/Xcode.app/Contents/Developer",
}
"""The whole environment a server starts with, plus its runtime's own variables."""

# The settings every oMLX config writes for its model (oMLX reads them from <base-path>/model_settings.json).
# qwen4_ple_ssd_offload false keeps the per-layer embedding table in memory, as production does.
_OMLX_MODEL_SETTINGS = {
    "max_context_window": CONTEXT_WINDOW,
    "max_tokens": 16384,
    "trust_remote_code": True,
    "qwen4_ple_ssd_offload": False,
    "is_default": True,
    "is_pinned": True,
}


@dataclass(frozen=True)
class Config:
    """One test server config.

    Attributes:
        name: The config's name, used in folder names and results, such as ``"omlx-dflash"``.
        kind: The runtime: ``"omlx"``, ``"mtplx"`` or ``"ollama"``.
        speculation: What drafts tokens, for labels: ``"off"``, ``"lmtp"`` (oMLX Lightning MTP), ``"mtp"``
            (MTPLX's or Ollama's MTP head) or ``"dflash"`` (the DFlash2 drafter).
        install: The runtime's install folder (with ``venv/``), or for Ollama the binary.
        port: The port it listens on.
        model_settings: oMLX only: settings added to ``_OMLX_MODEL_SETTINGS`` for this config.
        args: MTPLX only: arguments added to the shared ones.
        note: One line on what makes this config what it is.
    """

    name: str
    kind: str
    speculation: str
    install: Path
    port: int = PORT
    model_settings: dict = field(default_factory=dict)
    args: tuple[str, ...] = ()
    note: str = ""


CONFIGS: dict[str, Config] = {
    c.name: c
    for c in (
        Config(
            "omlx-off",
            "omlx",
            "off",
            TRIAL / "omlx-086rc1",
            model_settings={"mtp_enabled": False},
            note="oMLX 0.8.6rc1, continuous batching, no speculation",
        ),
        Config(
            "omlx-lmtp",
            "omlx",
            "lmtp",
            TRIAL / "omlx-086rc1",
            model_settings={"mtp_enabled": True},
            note="oMLX 0.8.6rc1, Lightning MTP: the model's MTP head drafts inside the batch",
        ),
        Config(
            "omlx-dflash",
            "omlx",
            "dflash",
            TRIAL / "omlx-086rc1",
            model_settings={"mtp_enabled": False, "dflash_enabled": True, "dflash_draft_model": str(DRAFTER_DIR)},
            note="oMLX 0.8.6rc1, the DFlash2 drafter on Lightning MTP's batched verify path (design doc 2.1)",
        ),
        Config(
            "mtplx-off",
            "mtplx",
            "off",
            TRIAL / "mtplx-v3",
            args=("--speculation", "off", "--no-mtp", "--scheduler-mode", "ar_batch"),
            note="MTPLX 3.0.0, no speculation, the ar_batch scheduler (batches plain decoding)",
        ),
        Config(
            "mtplx-mtp",
            "mtplx",
            "mtp",
            TRIAL / "mtplx-v3",
            args=("--speculation", "mtp"),
            note="MTPLX 3.0.0, MTP head, default scheduler (batches with speculation on)",
        ),
        Config(
            "mtplx-dflash",
            "mtplx",
            "dflash",
            TRIAL / "mtplx-v3",
            args=("--speculation", "block-drafter"),
            note="MTPLX 3.0.0, DFlash2 block drafter, default scheduler",
        ),
        Config(
            "ollama-mtp",
            "ollama",
            "mtp",
            OLLAMA_BIN,
            port=OLLAMA_PORT,
            note="Ollama 0.40.22, built-in MTP drafting (can't be turned off), 4 parallel slots",
        ),
        Config(
            "omlx085-lmtp",
            "omlx",
            "lmtp",
            TRIAL / "omlx-085",
            model_settings={"mtp_enabled": True},
            note="Spot check: oMLX 0.8.5 (production's version), Lightning MTP",
        ),
    )
}
"""Every config, by name. ``omlx085-lmtp`` is the spot check against production's oMLX version."""


@dataclass
class Launch:
    """Everything needed to start one config in one working folder. Built by ``launch_spec``.

    Attributes:
        argv: The command and its arguments.
        env: The complete environment.
        files: Files to write before starting, path to text.
        links: Symbolic links to create before starting, link path to target.
        cache_dirs: The runtime's prompt-cache folders, all inside the working folder. Their sizes are
            recorded and they're deleted when the server stops.
        model: The model id to send in requests. None for MTPLX, which names its model itself; it's read
            from ``/v1/models`` once the server is up.
        ready_path: The path that answers once the server is up.
        version_argv: A command that prints the runtime's version.
    """

    argv: list[str]
    env: dict[str, str]
    files: dict[Path, str] = field(default_factory=dict)
    links: dict[Path, Path] = field(default_factory=dict)
    cache_dirs: list[Path] = field(default_factory=list)
    model: str | None = None
    ready_path: str = "/v1/models"
    version_argv: list[str] = field(default_factory=list)


def launch_spec(cfg: Config, workdir: Path) -> Launch:
    """Build the command, environment and files that start ``cfg`` in ``workdir``. Starts nothing.

    Args:
        cfg: The config.
        workdir: The server's working folder, where its state, caches and log go.

    Returns:
        The Launch.

    Raises:
        ValueError: For an unknown runtime kind.
    """
    workdir = Path(workdir)
    env = dict(BASE_ENV)
    if cfg.kind == "omlx":
        omlx = str(cfg.install / "venv/bin/omlx")
        settings = {"version": 2, "models": {OMLX_MODEL: {**_OMLX_MODEL_SETTINGS, **cfg.model_settings}}}
        cache = workdir / "cache"
        return Launch(
            argv=[
                omlx,
                "serve",
                "--model-dir",
                str(workdir / "models"),
                "--base-path",
                str(workdir / "state"),
                "--host",
                "127.0.0.1",
                "--port",
                str(cfg.port),
                "--max-concurrent-requests",
                str(MAX_REQUESTS),
                "--no-hf-cache",
                "--headless",
                "--paged-ssd-cache-dir",
                str(cache),
                "--paged-ssd-cache-max-size",
                "50GB",
                "--hot-cache-max-size",
                "12GB",
            ],  # fmt: skip
            env=env,
            files={workdir / "state/model_settings.json": json.dumps(settings, indent=2) + "\n"},
            links={workdir / "models" / OMLX_MODEL: OMLX_MODEL_DIR},
            cache_dirs=[cache],
            model=OMLX_MODEL,
            version_argv=[omlx, "--version"],
        )
    if cfg.kind == "mtplx":
        mtplx = str(cfg.install / "venv/bin/mtplx")
        bank = workdir / "session-bank"
        return Launch(
            argv=[
                mtplx,
                "serve",
                "--model",
                str(MTPLX_MODEL_DIR),
                "--host",
                "127.0.0.1",
                "--port",
                str(cfg.port),
                "--no-auth",
                "--yes",
                "--context-window",
                str(CONTEXT_WINDOW),
                "--ssd-session-cache",
                "on",
                "--ssd-session-cache-dir",
                str(bank),
                *cfg.args,
            ],  # fmt: skip
            env=env,
            cache_dirs=[bank],
            model=None,
            version_argv=[mtplx, "--version"],
        )
    if cfg.kind == "ollama":
        env.update(
            OLLAMA_HOST=f"127.0.0.1:{cfg.port}",
            OLLAMA_MODELS=str(Path.home() / ".ollama/models"),
            OLLAMA_NUM_PARALLEL=str(MAX_REQUESTS),
            OLLAMA_CONTEXT_LENGTH=str(CONTEXT_WINDOW),
            OLLAMA_FLASH_ATTENTION="1",
            OLLAMA_KV_CACHE_TYPE="f16",
            OLLAMA_KEEP_ALIVE="-1",  # never unload the model during a notebook
            OLLAMA_MAX_LOADED_MODELS="1",
            OLLAMA_NOPRUNE="1",  # never delete model files from the shared store at startup
        )
        return Launch(
            argv=[str(cfg.install), "serve"],
            env=env,
            model=OLLAMA_MODEL,
            ready_path="/api/version",
            version_argv=[str(cfg.install), "--version"],
        )
    raise ValueError(cfg.kind)
