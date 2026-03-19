#!/usr/bin/env python3
"""Benchmark wrapper for FireRed-OCR.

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
import sys
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FireRed-OCR for one benchmark case")
    parser.add_argument(
        "--model-id",
        default="FireRedTeam/FireRed-OCR",
        help="Hugging Face model id",
    )
    parser.add_argument(
        "--dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default="bfloat16",
        help="Torch dtype used for model loading",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device_map argument",
    )
    parser.add_argument(
        "--attn-implementation",
        default=None,
        help="Optional attention backend, for example flash_attention_2",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=["official", "benchmark", "concat"],
        default="official",
        help="Use FireRed official prompt, benchmark prompt, or concatenate both",
    )
    parser.add_argument(
        "--worker",
        action="store_true",
        help="Keep the model loaded and serve newline-delimited JSON requests from stdin",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runtime = FireRedRuntime(args)

    if args.worker:
        return worker_loop(runtime)

    payload = json.load(sys.stdin)
    emit_response({"text": runtime.run(payload)})
    return 0


class FireRedRuntime:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args

        try:
            import torch
            from qwen_vl_utils import process_vision_info
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as exc:  # pragma: no cover - runtime dependency boundary
            raise SystemExit(
                "missing dependencies. install with: "
                "pip install torch transformers qwen-vl-utils accelerate"
            ) from exc

        load_kwargs: dict[str, Any] = {
            "device_map": args.device_map,
        }

        torch_dtype = resolve_dtype(args.dtype, torch)
        if torch_dtype is not None:
            load_kwargs["torch_dtype"] = torch_dtype

        if args.attn_implementation:
            load_kwargs["attn_implementation"] = args.attn_implementation

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model_id,
            **load_kwargs,
        )
        self.processor = AutoProcessor.from_pretrained(args.model_id)
        self.process_vision_info = process_vision_info

    def run(self, payload: dict[str, Any]) -> str:
        benchmark_prompt = str(payload.get("prompt") or default_prompt())
        prompt = resolve_prompt(self.args.prompt_mode, benchmark_prompt)
        images = payload.get("images") or []
        max_output_tokens = int(payload.get("max_output_tokens") or 4096)

        if not images:
            raise ValueError("no images provided")

        messages = build_messages(images, prompt)
        text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        image_inputs, video_inputs = self.process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        generated_ids = self.model.generate(**inputs, max_new_tokens=max_output_tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        return output_text[0].strip()


def worker_loop(runtime: FireRedRuntime) -> int:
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


def build_messages(images: list[str], prompt: str) -> list[dict[str, Any]]:
    content: list[dict[str, str]] = []

    for image in images:
        content.append({"type": "image", "image": image})

    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def resolve_dtype(dtype_name: str, torch_module: Any) -> Any:
    if dtype_name == "auto":
        return None
    if dtype_name == "bfloat16":
        return torch_module.bfloat16
    if dtype_name == "float16":
        return torch_module.float16
    if dtype_name == "float32":
        return torch_module.float32
    raise ValueError(f"unsupported dtype: {dtype_name}")


def default_prompt() -> str:
    return (
        "Extract all visible text exactly as written. Preserve reading order and keep "
        "tables, formulas, and hierarchical structure understandable in Markdown."
    )


def firered_official_prompt() -> str:
    return r"""You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:

            1. Text Processing:
            - Accurately recognize all text content in the PDF image without guessing or inferring.
            - Convert the recognized text into Markdown format.
            - Maintain the original document structure, including headings, paragraphs, lists, etc.

            2. Mathematical Formula Processing:
            - Convert all mathematical formulas to LaTeX format.
            - Enclose inline formulas with,(,). For example: This is an inline formula,( E = mc^2,)
            - Enclose block formulas with,\[,\]. For example:,[,frac{-b,pm,sqrt{b^2 - 4ac}}{2a},]

            3. Table Processing:
            - Convert tables to HTML format.
            - Wrap the entire table with <table> and </table>.

            4. Figure Handling:
            - Ignore figures content in the PDF image. Do not attempt to describe or convert images.

            5. Output Format:
            - Ensure the output Markdown document has a clear structure with appropriate line breaks between elements.
            - For complex layouts, try to maintain the original document's structure and format as closely as possible.

            Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments.
            """


def resolve_prompt(mode: str, benchmark_prompt: str) -> str:
    official = firered_official_prompt().strip()
    benchmark = benchmark_prompt.strip()

    if mode == "official":
        return official
    if mode == "benchmark":
        return benchmark
    return f"{official}\n\nAdditional benchmark instruction:\n{benchmark}"


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:  # pragma: no cover - defensive wrapper boundary
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1)
