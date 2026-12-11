"""Phase 5: point the Hermes `qwen4bench` profile at a server, with no fallbacks.

  python3 -I phase5/hermes_profile.py <base-url> <model>
  python3 -I phase5/hermes_profile.py http://127.0.0.1:8003/v1 Qwen4-35B-A3B-oQ4e-mtp

Uses `hermes -p qwen4bench config set`, so only that profile's config.yaml changes (a backup is
kept next to it as config.yaml.orig on first use). The default profile is never touched.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

CFG = Path.home() / ".hermes/profiles/qwen4bench/config.yaml"


def hset(key, value):
    subprocess.run(["hermes", "-p", "qwen4bench", "config", "set", key, value], check=True, stdout=subprocess.DEVNULL)


def hget(key):
    return subprocess.run(
        ["hermes", "-p", "qwen4bench", "config", "get", key], capture_output=True, text=True
    ).stdout.strip()


def main():
    url, model = sys.argv[1:3]
    orig = CFG.with_name("config.yaml.orig")
    if not orig.exists():
        shutil.copy2(CFG, orig)
    hset("providers.omlx-bench.name", "oMLX bench")
    hset("providers.omlx-bench.base_url", url)
    hset("providers.omlx-bench.default_model", model)
    hset("providers.omlx-bench.discover_models", "false")
    hset("providers.omlx-bench.models", json.dumps({model: {"context_length": 65536}}))  # model ids contain dots
    hset("model.provider", "omlx-bench")
    hset("model.base_url", url)
    hset("model.default", model)
    hset("fallback_providers", "[]")
    # helper models (context compression, session titles) also go to the bench server, so every call is measured
    hset("auxiliary.compression", json.dumps({"provider": "omlx-bench", "model": model, "reasoning_effort": "low"}))
    hset("auxiliary.title_generation", json.dumps({"provider": "omlx-bench", "model": model, "base_url": url}))
    for k in (
        "model.provider",
        "model.base_url",
        "model.default",
        "fallback_providers",
        "agent.reasoning_effort",
        "auxiliary.compression",
        "auxiliary.title_generation",
    ):
        print(f"{k}: {hget(k)}")


if __name__ == "__main__":
    main()
