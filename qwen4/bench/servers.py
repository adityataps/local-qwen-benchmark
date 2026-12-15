"""Server control: the thirteen test server configs, and how each one is started (design doc, sections 2 and 4).

Each config in ``CONFIGS`` is one runtime with one set of settings, such as ``omlx-dflash`` (oMLX 0.8.6rc1
with the DFlash2 drafter). The last five were added on 2026-12-13 (design doc, section 2.2): Ollama's
DFlash2 build, and oMLX 0.8.6rc2 and MTPLX 3.0.1 with speculation on. ``launch_spec`` turns a config into the exact command, environment and files
that start it, without starting anything; the tests check those.

Settings every config shares (agreed 2026-12-12):
    Context window 131072 tokens, so 100K-token prompts fit.
    At most 4 requests at once on the server side (the tests never send more).
    Full-precision KV cache: Ollama's f16 is set explicitly; oMLX and MTPLX don't quantize it by default.
    A clean environment: only the variables listed here, so nothing in a shell or LaunchAgent changes a
    server's settings. ``HF_HUB_OFFLINE=1``, so no runtime downloads anything.
    Fresh prompt-cache folders inside the server's own working folder, deleted after its notebook.

Starting and stopping is ``Server``::

    with Server(CONFIGS["omlx-lmtp"]).start() as srv:   # fresh working folder, waits until ready
        srv.load_check()                                 # 37 * 43, must answer 1591
        srv.warm_up()                                    # unmeasured requests at 1, 2 and 4 at once
        offset = srv.log_offset()                        # for telemetry.spec_stats
        ...                                              # the notebook's cells, against srv.runtime
    # leaving the block stops the server, records the cache folders' sizes and deletes them

Each start writes ``server.json`` in its working folder: the config, command, environment, version, process
id, ready time, load check, warm-up and cache sizes. Never any reply text.

Ports: oMLX and MTPLX on 8003, Ollama on 11435. Production uses 8002 (oMLX) and 11434 (Ollama.app), and is
never touched here.

Weights:
    oMLX      mlx-community/Qwen4-35B-A3B-oQ4e-mtp @ 1818a053e7, in omlx-085/models/. All three oMLX
              versions load the same folder.
    MTPLX     Qwen4-35B-A3B-MTPLX-Optimized-Speed, in mtplx-v3/models/. MTPLX 3.0.0 and 3.0.1 load the
              same pack.
    Ollama    qwen4:35b-a3b, from Ollama's own model store (~/.ollama/models). ``ollama-dflash`` uses
              qwen4:35b-a3b-dflash2-nvfp4 (manifest 43527c09f44f): NVFP4 weights with a DFlash2 drafter
              inside the model, so its weights differ from every other config's.
    DFlash2   RadixArk/Qwen4-35B-A3B-Dflash2 @ 162f0a55, the copy in MTPLX's pack (block_drafter/). The
              oMLX and MTPLX DFlash configs use this one folder.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from bench import client, telemetry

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
OLLAMA_DFLASH_MODEL = "qwen4:35b-a3b-dflash2-nvfp4"
OLLAMA_STORE = Path.home() / ".ollama/models"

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
        model: Ollama only: the model tag to request.
        like: An earlier config whose measured unit times estimate this one's until it has its own.
        note: One line on what makes this config what it is.
    """

    name: str
    kind: str
    speculation: str
    install: Path
    port: int = PORT
    model_settings: dict = field(default_factory=dict)
    args: tuple[str, ...] = ()
    model: str = OLLAMA_MODEL
    like: str | None = None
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
        # Added 2026-12-13 (design doc, section 2.2).
        Config(
            "ollama-dflash",
            "ollama",
            "dflash",
            OLLAMA_BIN,
            port=OLLAMA_PORT,
            model=OLLAMA_DFLASH_MODEL,
            like="ollama-mtp",
            note="Ollama 0.40.22, NVFP4 weights with a built-in DFlash2 drafter, 4 parallel slots",
        ),
        Config(
            "omlx086rc2-lmtp",
            "omlx",
            "lmtp",
            TRIAL / "omlx-086rc2",
            model_settings={"mtp_enabled": True},
            like="omlx-lmtp",
            note="oMLX 0.8.6rc2, Lightning MTP (rc2: one-kernel verify for several Qwen4 requests)",
        ),
        Config(
            "omlx086rc2-dflash",
            "omlx",
            "dflash",
            TRIAL / "omlx-086rc2",
            model_settings={"mtp_enabled": False, "dflash_enabled": True, "dflash_draft_model": str(DRAFTER_DIR)},
            like="omlx-dflash",
            note="oMLX 0.8.6rc2, DFlash2 (rc2: confidence-sized verify, drafter loaded at its default 4-bit)",
        ),
        Config(
            "mtplx301-mtp",
            "mtplx",
            "mtp",
            TRIAL / "mtplx-v301",
            args=("--speculation", "mtp"),
            like="mtplx-mtp",
            note="MTPLX 3.0.1, MTP head, default scheduler (3.0.1: session-bank and long-session cache fixes)",
        ),
        Config(
            "mtplx301-dflash",
            "mtplx",
            "dflash",
            TRIAL / "mtplx-v301",
            args=("--speculation", "block-drafter"),
            like="mtplx-dflash",
            note="MTPLX 3.0.1, DFlash2 block drafter, default scheduler (3.0.1: block-drafter snapshot fixes)",
        ),
    )
}
"""Every config, by name. ``omlx085-lmtp`` is the spot check against production's oMLX version. The last
five, added 2026-12-13, run every phase three times like the first seven."""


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
            OLLAMA_MODELS=str(OLLAMA_STORE),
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
            model=cfg.model,
            ready_path="/api/version",
            version_argv=[str(cfg.install), "--version"],
        )
    raise ValueError(cfg.kind)


class ServerError(RuntimeError):
    """A test server couldn't be started, didn't come up, or failed its load check."""


LOAD_CHECK = "What is 37*43? Reply with only the number."
"""The load check's question. The answer must contain ``1591``."""


class Server:
    """One test server process: start it in a fresh working folder, check it, stop it.

    Attributes:
        cfg: The config.
        workdir: The working folder: state, caches, ``server.log`` and ``server.json``.
        launch: The Launch built for it.
        proc: The server process, once started.
        runtime: How ``client`` reaches it, once it's ready.
        info: What goes in ``server.json``.
    """

    def __init__(self, cfg: Config, workdir: Path | None = None, launch: Launch | None = None):
        """Prepare, without starting anything.

        Args:
            cfg: The config.
            workdir: The working folder. By default a new one, ``SERVERS_DIR/<config>/<UTC time>``.
            launch: Use this Launch instead of ``launch_spec``'s. For tests.
        """
        self.cfg = cfg
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        self.workdir = Path(workdir) if workdir else SERVERS_DIR / cfg.name / stamp
        self.launch = launch or launch_spec(cfg, self.workdir)
        self.proc: subprocess.Popen | None = None
        self.runtime: client.Runtime | None = None
        self.info: dict = {
            "config": cfg.name,
            "kind": cfg.kind,
            "speculation": cfg.speculation,
            "note": cfg.note,
            "workdir": str(self.workdir.relative_to(SERVERS_DIR)) if self.workdir.is_relative_to(SERVERS_DIR) else None,
        }

    @property
    def base_url(self) -> str:
        """The server's address, such as ``http://127.0.0.1:8003``."""
        return f"http://127.0.0.1:{self.cfg.port}"

    @property
    def log_path(self) -> Path:
        """The server's combined stdout and stderr."""
        return self.workdir / "server.log"

    def log_offset(self) -> int:
        """The log's current size in bytes. Pass it to ``telemetry.spec_stats`` to read only what follows."""
        return self.log_path.stat().st_size if self.log_path.exists() else 0

    # ---------------------------------------------------------------- start

    def start(self, quiet_production: bool = True, ready_timeout_s: float = 900.0) -> Server:
        """Start the server and wait until it answers.

        Args:
            quiet_production: Refuse to start unless nothing listens on production's ports
                (``PRODUCTION_PORTS``), so a measurement never shares the machine with production. Run
                ``ops/ops.sh down`` first. Tests turn this off.
            ready_timeout_s: How long to wait for the model to load.

        Returns:
            This Server, so ``with Server(cfg).start() as srv:`` works.

        Raises:
            ServerError: The port is busy, production is up, the working folder was already used, the
                process exited before it was ready, or it wasn't ready in time. A process that started is
                stopped before raising.
        """
        if port_open(self.cfg.port):
            raise ServerError(f"port {self.cfg.port} is busy")
        if quiet_production:
            busy = [f"{name} (:{port})" for name, port in PRODUCTION_PORTS.items() if port_open(port)]
            if busy:
                raise ServerError(f"production is up: {', '.join(busy)}; run ops/ops.sh down first")
        if self.workdir.exists() and any(self.workdir.iterdir()):
            raise ServerError(f"{self.workdir} was already used")
        self._prepare()
        self.info.update(
            argv=self.launch.argv,
            env=self.launch.env,
            version=_version(self.launch.version_argv, self.launch.env),
            port=self.cfg.port,
            cache_dirs=[str(d) for d in self.launch.cache_dirs],
        )
        log = open(self.log_path, "ab")
        try:
            self.proc = subprocess.Popen(
                self.launch.argv,
                env=self.launch.env,
                cwd=self.workdir,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,  # its own process group, so stop() reaches its children too
            )
        finally:
            log.close()
        self.info.update(pid=self.proc.pid, started_at=time.time())
        self._save()
        try:
            self._wait_ready(ready_timeout_s)
            self.runtime = client.Runtime(self.cfg.kind, self.base_url, self.launch.model or self._served_model())
        except BaseException:
            self.stop()
            raise
        self.info.update(ready_at=time.time(), model=self.runtime.model)
        self.info["load_s"] = self.info["ready_at"] - self.info["started_at"]
        self._save()
        return self

    def _prepare(self) -> None:
        """Create the working folder, its settings files, model links and empty cache folders."""
        self.workdir.mkdir(parents=True, exist_ok=True)
        for path, text in self.launch.files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        for link, target in self.launch.links.items():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(target)
        for d in self.launch.cache_dirs:
            d.mkdir(parents=True, exist_ok=True)

    def _wait_ready(self, timeout_s: float) -> None:
        """Poll the ready path every 2 s until it answers 200, the process exits, or time runs out."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise ServerError(
                    f"{self.cfg.name} exited with {self.proc.returncode} before it was ready; see {self.log_path}"
                )
            if _get(self.base_url + self.launch.ready_path, timeout_s=3) is not None:
                return
            time.sleep(2)
        raise ServerError(f"{self.cfg.name} wasn't ready after {timeout_s:.0f} s; see {self.log_path}")

    def _served_model(self) -> str:
        """The first model id in ``/v1/models`` (MTPLX names its model itself)."""
        body = _get(self.base_url + "/v1/models", timeout_s=10)
        try:
            return json.loads(body)["data"][0]["id"]
        except (TypeError, ValueError, KeyError, IndexError) as e:
            raise ServerError(f"couldn't read the model id from /v1/models: {e}") from e

    # ---------------------------------------------------------------- checks

    def load_check(self, timeout_s: float = 600.0) -> None:
        """Ask ``LOAD_CHECK`` with thinking off and require ``1591`` in the reply.

        The first request also loads Ollama's model. Records whether it passed and how long it took, never
        the reply.

        Raises:
            ServerError: The request failed or the answer was wrong.
        """
        r = client.send(
            self.runtime,
            client.Request("load-check", [{"role": "user", "content": LOAD_CHECK}], 32, "off", timeout_s=timeout_s),
        )
        passed = r.ok and "1591" in r.content
        self.info["load_check"] = {"passed": passed, "s": r.t_done - r.t_send, "error": r.error}
        self._save()
        if not passed:
            raise ServerError(f"load check failed: {r.error or 'wrong answer'}")

    def warm_up(self, concurrency: tuple[int, ...] = (1, 2, 4), max_tokens: int = 64) -> None:
        """Unmeasured requests at each concurrency, so first-use kernel compiles happen here.

        Each round sends ``n`` different short questions at once, thinking off. Records each round's
        duration and how many succeeded. Failures are recorded, not raised: the load check already showed
        the server answers, and the cells will record any errors that persist.
        """
        rounds = []
        for n in concurrency:
            reqs = [
                client.Request(f"warm-up/c{n}/{i}", [{"role": "user", "content": f"Count from {i + 1} to {i + 20}."}], max_tokens, "off")
                for i in range(n)
            ]  # fmt: skip
            results: list = [None] * n

            def run(i, req, results=results):
                results[i] = client.send(self.runtime, req)

            t0 = time.time()
            threads = [threading.Thread(target=run, args=(i, q)) for i, q in enumerate(reqs)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            rounds.append({"concurrency": n, "ok": sum(r.ok for r in results), "s": time.time() - t0})
        self.info["warm_up"] = rounds
        self._save()

    # ---------------------------------------------------------------- stop

    def stop(self, timeout_s: float = 60.0, delete_caches: bool = True) -> None:
        """Stop the server, then record the cache folders' sizes and delete them.

        Sends SIGTERM to the server's process group, waits up to ``timeout_s``, then SIGKILL. Only this
        server's own process group is signalled. Safe to call more than once.

        Args:
            timeout_s: How long to wait after SIGTERM.
            delete_caches: Delete the cache folders after recording their sizes (the agreed default).
        """
        if self.proc is not None and self.proc.returncode is None:
            _signal_group(self.proc, signal.SIGTERM)
            try:
                self.proc.wait(timeout=timeout_s)
                self.info["stop"] = "terminated"
            except subprocess.TimeoutExpired:
                _signal_group(self.proc, signal.SIGKILL)
                self.proc.wait(timeout=30)
                self.info["stop"] = "killed"
            self.info.update(stopped_at=time.time(), exit_code=self.proc.returncode)
        if self.launch.cache_dirs and "cache_bytes" not in self.info:
            self.info["cache_bytes"] = {str(d): telemetry.dir_bytes(d) for d in self.launch.cache_dirs}
            if delete_caches:
                for d in self.launch.cache_dirs:
                    if d.is_relative_to(self.workdir):  # never anything outside the working folder
                        shutil.rmtree(d, ignore_errors=True)
                self.info["caches_deleted"] = True
        if self.workdir.exists():
            self._save()

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def _save(self) -> None:
        """Write ``server.json``."""
        (self.workdir / "server.json").write_text(json.dumps(self.info, indent=2, default=str) + "\n")


# ---------------------------------------------------------------- helpers


def port_open(port: int, host: str = "127.0.0.1") -> bool:
    """True if something accepts connections on ``host:port``."""
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def _get(url: str, timeout_s: float) -> bytes | None:
    """GET ``url``; the body on HTTP 200, else None (any error, including connection refused)."""
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers={"Authorization": "Bearer bench"}), timeout=timeout_s
        ) as r:
            return r.read() if r.status == 200 else None
    except (urllib.error.URLError, OSError, ValueError):
        return None


def _version(argv: list[str], env: dict[str, str]) -> str | None:
    """The version number the version command prints, such as ``0.8.6rc1``, or None if it fails.

    Takes the last ``N.N.N...`` in the output: ``omlx`` prints ``0.8.5``, ``mtplx`` prints
    ``mtplx 3.0.0``, and ``ollama`` with no server on its port prints warnings ending in
    ``client version is 0.40.22``.
    """
    if not argv:
        return None
    try:
        out = subprocess.run(argv, env=env, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    found = re.findall(r"\d+\.\d+\.\d+[0-9A-Za-z.+-]*", out.stdout + out.stderr)
    return found[-1] if found else None


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    """Send ``sig`` to ``proc``'s process group (it was started in its own session)."""
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        pass
