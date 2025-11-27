#!/usr/bin/env python3
"""
Utility script for exporting the bundled TensorFlow SavedModel to ONNX format.

Example:
    python3 convert.py --saved_model model/saved_model --output model/id_card_detector.onnx --opset 16
"""

import argparse
import os
import sys


def _resolve(path):
    """Return an absolute version of *path* with user variables expanded."""
    return os.path.abspath(os.path.expanduser(path))


def parse_args():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_saved_model = os.path.join(script_dir, "model", "saved_model")
    default_output = os.path.join(script_dir, "model", "id_card_detector.onnx")

    parser = argparse.ArgumentParser(
        description="Convert a TensorFlow SavedModel to ONNX using tf2onnx."
    )
    parser.add_argument(
        "--saved_model",
        default=default_saved_model,
        help=f"Path to the SavedModel directory (default: {default_saved_model})",
    )
    parser.add_argument(
        "--output",
        default=default_output,
        help=f"Output ONNX file path (default: {default_output})",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=16,
        help="ONNX opset version to target (default: 16)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    saved_model_dir = _resolve(args.saved_model)
    output_path = _resolve(args.output)

    if not os.path.isdir(saved_model_dir):
        print(f"SavedModel directory not found: {saved_model_dir}", file=sys.stderr)
        return 1

    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.isdir(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    try:
        import tf2onnx
    except ImportError:
        print(
            "Missing dependency: tf2onnx. Install it with 'pip install tf2onnx'.",
            file=sys.stderr,
        )
        return 1

    try:
        print(
            f"Converting SavedModel at '{saved_model_dir}' -> '{output_path}' "
            f"(opset={args.opset})..."
        )
        tf2onnx.convert.from_saved_model(
            saved_model_dir,
            output_path=output_path,
            opset=args.opset,
        )
    except Exception as exc:
        print(f"Conversion failed: {exc}", file=sys.stderr)
        return 1

    print(f"ONNX model written to {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
