"""Prepare pinned isolated oMLX runtime/model views without loading a model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qwen_bench.mtp_norm_overlay import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-venv', type=Path, required=True)
    parser.add_argument('--source-view', type=Path, required=True)
    parser.add_argument('--overlay', type=Path, required=True)
    parser.add_argument('--model-view', type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = prepare(args.native_venv, args.source_view, args.overlay, args.model_view)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, 'Preparation refused: '+str(exc)+'\n')
    print(json.dumps({key:manifest[key] for key in
                     ['status','overlay','model_view','patched_source_sha256','config_sha256']}, indent=2))


if __name__ == '__main__': main()
