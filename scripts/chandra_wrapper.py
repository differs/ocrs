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
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Chandra OCR for one benchmark case")
    parser.add_argument("--method", choices=["hf", "vllm"], default="hf")
    parser.add_argument(
        "--output-format",
        choices=["markdown", "html"],
        default="markdown",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=["official", "benchmark", "concat"],
        default="official",
        help="Use Chandra official prompt, benchmark prompt, or concatenate both",
    )
    parser.add_argument(
        "--keep-headers-footers",
        action="store_true",
        help="Keep headers and footers in the extracted output",
    )
    parser.add_argument(
        "--include-images",
        action="store_true",
        help="Let Chandra extract images into the output",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Keep the model loaded and serve newline-delimited JSON requests from stdin",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runtime = ChandraRuntime(args)

    if args.worker:
        return worker_loop(runtime)

    payload = json.load(sys.stdin)
    emit_response({"text": runtime.run(payload)})
    return 0


class ChandraRuntime:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

        try:
            from chandra.input import load_file
            from chandra.model import BatchInputItem, InferenceManager
            from chandra.prompts import PROMPT_MAPPING
        except ImportError as exc:  # pragma: no cover - runtime dependency boundary
            raise SystemExit(
                "missing dependencies. install with: pip install chandra-ocr[hf]"
            ) from exc

        self.load_file = load_file
        self.batch_input_item = BatchInputItem
        self.prompt_mapping = PROMPT_MAPPING
        self.manager = InferenceManager(method=args.method)

    def run(self, payload: dict[str, Any]) -> str:
        sources = payload.get("images") or []
        if not sources:
            raise ValueError("no images provided")

        max_output_tokens = int(payload.get("max_output_tokens") or 2048)
        benchmark_prompt = str(payload.get("prompt") or default_prompt())
        prompt, prompt_type = resolve_prompt(
            self.args.prompt_mode,
            benchmark_prompt,
            self.prompt_mapping["ocr_layout"],
        )

        with tempfile.TemporaryDirectory(prefix="ocrs-chandra-") as tmp_dir:
            temp_root = Path(tmp_dir)
            batch = []

            for index, source in enumerate(sources):
                local_path = materialize_input(source, temp_root / f"input-{index}")
                images = self.load_file(str(local_path), {})
                for image in images:
                    if prompt_type is not None:
                        batch.append(
                            self.batch_input_item(
                                image=image,
                                prompt_type=prompt_type,
                            )
                        )
                    else:
                        batch.append(
                            self.batch_input_item(
                                image=image,
                                prompt=prompt,
                            )
                        )

            results = self.manager.generate(
                batch,
                max_output_tokens=max_output_tokens,
                include_images=self.args.include_images,
                include_headers_footers=self.args.keep_headers_footers,
            )

        return "\n\n".join(format_output(result, self.args.output_format) for result in results)


def default_prompt() -> str:
    return (
        "Extract all visible text exactly as written. Preserve reading order and keep "
        "tables, formulas, and hierarchical structure understandable in Markdown."
    )


def resolve_prompt(
    mode: str,
    benchmark_prompt: str,
    official_prompt: str,
) -> tuple[str | None, str | None]:
    benchmark = benchmark_prompt.strip()

    if mode == "official":
        return None, "ocr_layout"
    if mode == "benchmark":
        return benchmark, None
    return f"{official_prompt}\n\nAdditional benchmark instruction:\n{benchmark}", None


def format_output(result: Any, output_format: str) -> str:
    if output_format == "html":
        return result.html.strip()
    return result.markdown.strip()


def materialize_input(source: str, target: Path) -> Path:
    if source.startswith("http://") or source.startswith("https://"):
        parsed = urllib.parse.urlparse(source)
        suffix = Path(parsed.path).suffix or ".bin"
        target = target.with_suffix(suffix)
        with urllib.request.urlopen(source) as response, open(target, "wb") as output:
            shutil.copyfileobj(response, output)
        return target

    return Path(source).expanduser().resolve()


def worker_loop(runtime: ChandraRuntime) -> int:
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue

        try:
            payload = json.loads(line)
            emit_response({"text": runtime.run(payload)})
        except Exception as exc:  # pragma: no cover - defensive worker boundary
            emit_response({"error": str(exc)})

    return 0


def emit_response(payload: dict[str, Any]) -> None:
    json.dump(payload, sys.stdout, ensure_ascii=False)
    sys.stdout.write("\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover - defensive wrapper boundary
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
