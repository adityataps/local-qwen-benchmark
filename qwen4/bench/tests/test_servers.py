"""Tests for bench/servers.py. Nothing here starts a real runtime.

uv run python -m unittest discover -s bench/tests      (from qwen4/)
"""

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the qwen4/ folder

from bench import servers  # noqa: E402

W = Path("/tmp/bench-test-workdir")


def flag(argv, name):
    """The value after ``name`` in ``argv``."""
    return argv[argv.index(name) + 1]


class ConfigTest(unittest.TestCase):
    def test_the_eight_configs(self):
        """The agreed configs, each with a known runtime and speculation label."""
        self.assertEqual(
            sorted(servers.CONFIGS),
            sorted(
                [
                    "omlx-off",
                    "omlx-lmtp",
                    "omlx-dflash",
                    "mtplx-off",
                    "mtplx-mtp",
                    "mtplx-dflash",
                    "ollama-mtp",
                    "omlx085-lmtp",
                ]
            ),
        )
        for c in servers.CONFIGS.values():
            self.assertIn(c.kind, ("omlx", "mtplx", "ollama"))
            self.assertIn(c.speculation, ("off", "lmtp", "mtp", "dflash"))
            self.assertTrue(c.note)

    def test_shared_settings_everywhere(self):
        """Every config: context 131072, at most 4 requests, a clean environment, offline, never a production port."""
        for c in servers.CONFIGS.values():
            spec = servers.launch_spec(c, W)
            self.assertNotIn(c.port, servers.PRODUCTION_PORTS.values())
            self.assertEqual(spec.env["HF_HUB_OFFLINE"], "1")
            self.assertTrue(set(servers.BASE_ENV) <= set(spec.env))
            extra = set(spec.env) - set(servers.BASE_ENV)
            self.assertTrue(all(k.startswith("OLLAMA_") for k in extra), extra)
            self.assertTrue(all(str(d).startswith(str(W)) for d in spec.cache_dirs))
            if c.kind == "omlx":
                st = json.loads(spec.files[W / "state/model_settings.json"])["models"][servers.OMLX_MODEL]
                self.assertEqual(st["max_context_window"], 131072)
                self.assertEqual(flag(spec.argv, "--max-concurrent-requests"), "4")
            elif c.kind == "mtplx":
                self.assertEqual(flag(spec.argv, "--context-window"), "131072")
            else:
                self.assertEqual((spec.env["OLLAMA_CONTEXT_LENGTH"], spec.env["OLLAMA_NUM_PARALLEL"]), ("131072", "4"))

    def test_omlx_speculation_settings(self):
        """off: no MTP; lmtp: MTP; dflash: DFlash with the shared drafter and MTP off (they exclude each other)."""

        def st(name):
            spec = servers.launch_spec(servers.CONFIGS[name], W)
            return json.loads(spec.files[W / "state/model_settings.json"])["models"][servers.OMLX_MODEL]

        self.assertFalse(st("omlx-off")["mtp_enabled"])
        self.assertTrue(st("omlx-lmtp")["mtp_enabled"])
        self.assertTrue(st("omlx085-lmtp")["mtp_enabled"])
        d = st("omlx-dflash")
        self.assertEqual((d["mtp_enabled"], d["dflash_enabled"]), (False, True))
        self.assertEqual(d["dflash_draft_model"], str(servers.DRAFTER_DIR))
        self.assertIn("omlx-085", servers.launch_spec(servers.CONFIGS["omlx085-lmtp"], W).argv[0])
        self.assertIn("omlx-086rc1", servers.launch_spec(servers.CONFIGS["omlx-dflash"], W).argv[0])
        spec = servers.launch_spec(servers.CONFIGS["omlx-off"], W)
        self.assertEqual(spec.links, {W / "models" / servers.OMLX_MODEL: servers.OMLX_MODEL_DIR})
        self.assertEqual(flag(spec.argv, "--paged-ssd-cache-dir"), str(W / "cache"))

    def test_mtplx_speculation_and_scheduler(self):
        """off uses ar_batch and no MTP head; mtp and dflash use the default scheduler."""
        off = servers.launch_spec(servers.CONFIGS["mtplx-off"], W).argv
        self.assertEqual((flag(off, "--speculation"), flag(off, "--scheduler-mode")), ("off", "ar_batch"))
        self.assertIn("--no-mtp", off)
        for name, mode in (("mtplx-mtp", "mtp"), ("mtplx-dflash", "block-drafter")):
            argv = servers.launch_spec(servers.CONFIGS[name], W).argv
            self.assertEqual(flag(argv, "--speculation"), mode)
            self.assertNotIn("--scheduler-mode", argv)
        self.assertEqual(flag(off, "--ssd-session-cache-dir"), str(W / "session-bank"))

    def test_ollama_environment(self):
        """f16 KV cache, flash attention, model kept loaded, store never pruned, its own port."""
        env = servers.launch_spec(servers.CONFIGS["ollama-mtp"], W).env
        self.assertEqual(env["OLLAMA_KV_CACHE_TYPE"], "f16")
        self.assertEqual(env["OLLAMA_FLASH_ATTENTION"], "1")
        self.assertEqual(env["OLLAMA_KEEP_ALIVE"], "-1")
        self.assertEqual(env["OLLAMA_NOPRUNE"], "1")
        self.assertEqual(env["OLLAMA_HOST"], "127.0.0.1:11435")

    def test_unknown_kind(self):
        """An unknown runtime kind is refused."""
        with self.assertRaises(ValueError):
            servers.launch_spec(servers.Config("x", "vllm", "off", Path("/x")), W)


if __name__ == "__main__":
    unittest.main()
