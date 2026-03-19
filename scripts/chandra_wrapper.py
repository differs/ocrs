#!/usr/bin/env python3
"""Benchmark wrapper for Chandra OCR.

Reads JSON from stdin:
{
  "prompt": "...",
  "images": ["/abs/path/a.png", "https://..."],
  "detail": "auto",
  "max_output_tokens": 2048
}

Writes JSON to stdout:
{
  "text": "..."
}
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Chandra OCR for one benchmark case")
    parser.add_argument("--method", choices=["hf", "vllm"], default="hf")
    parser.add_argument(
        "--output-format",
        choices=["markdown", "html"],
        default="markdown",
    )
    parser.add_argument(
        "--keep-headers-footers",
        action="store_true",
        help="Keep headers and footers in the extracted output",
    )
    parser.add_argument(
        "--include-images",
        action="store_true",
        help="Let Chandra extract images into the output directory",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    payload = json.load(sys.stdin)

    images = payload.get("images") or []
    if not images:
        raise SystemExit("no images provided")

    max_output_tokens = int(payload.get("max_output_tokens") or 2048)

    with tempfile.TemporaryDirectory(prefix="ocrs-chandra-") as tmp_dir:
        temp_root = Path(tmp_dir)
        outputs = []

        for index, image in enumerate(images):
            input_path = materialize_input(image, temp_root / f"input-{index}")
            case_output_dir = temp_root / f"out-{index}"
            case_output_dir.mkdir(parents=True, exist_ok=True)

            command = [
                "chandra",
                str(input_path),
                str(case_output_dir),
                "--method",
                args.method,
                "--max-output-tokens",
                str(max_output_tokens),
            ]

            command.append(
                "--include-images" if args.include_images else "--no-images"
            )
            command.append(
                "--include-headers-footers"
                if args.keep_headers_footers
                else "--no-headers-footers"
            )

            subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            outputs.append(read_output(case_output_dir, args.output_format))

    json.dump({"text": "\n\n".join(outputs)}, sys.stdout, ensure_ascii=False)
    return 0


def materialize_input(source: str, target: Path) -> Path:
    if source.startswith("http://") or source.startswith("https://"):
        parsed = urllib.parse.urlparse(source)
        suffix = Path(parsed.path).suffix or ".bin"
        target = target.with_suffix(suffix)
        with urllib.request.urlopen(source) as response, open(target, "wb") as output:
            shutil.copyfileobj(response, output)
        return target

    source_path = Path(source).expanduser().resolve()
    suffix = source_path.suffix or ".bin"
    target = target.with_suffix(suffix)
    shutil.copy2(source_path, target)
    return target


def read_output(output_dir: Path, output_format: str) -> str:
    suffix = ".md" if output_format == "markdown" else ".html"
    candidates = sorted(output_dir.rglob(f"*{suffix}"))
    if not candidates:
        raise FileNotFoundError(f"no {suffix} output produced under {output_dir}")

    return candidates[0].read_text(encoding="utf-8").strip()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.decode("utf-8", errors="replace").strip()
        print(
            json.dumps(
                {
                    "error": f"chandra command failed with code {exc.returncode}: {stderr}"
                },
                ensure_ascii=False,
            ),
            file=sys.stderr,
        )
        raise SystemExit(exc.returncode)
    except Exception as exc:  # pragma: no cover - defensive wrapper boundary
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
