"""Single-configuration tissue segmentation without reference annotations."""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
from pathlib import Path
from typing import Sequence

from segmenteer.cli.commands import (
    _make_segmenter,
    _constructor_defaults,
    _normalise_params,
    _parse_set,
    _validate_atlas_params,
    _validate_constructor,
    _validate_output_policy,
)
from segmenteer.cli.datasets import load_dataset
from segmenteer.cli.registry import METHODS, TRIDENT_MODEL_IDS, get_class
from segmenteer.runner import SLIDE_ORDERS, SUPPORTED_WSI_SUFFIXES


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="segmenteer inference",
        description="Generate predictions for one method configuration.",
    )
    parser.add_argument("method", choices=sorted(METHODS), help="Segmentation method")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--dataset", type=Path, help="WSI directory or CSV of slide paths")
    inputs.add_argument("--image", type=Path, help="Single WSI")
    parser.add_argument("--output-dir", type=Path, help="Default: outputs/inference or outputs/benchmark with --benchmark")
    parser.add_argument(
        "--format", "--output-format", dest="output_format",
        choices=("mask", "geojson", "xml"), default="mask",
    )
    parser.add_argument("--checkpoint", "--checkpoint-path", dest="checkpoint_path", type=Path, help="Local model checkpoint, when supported")
    parser.add_argument("--model-dir", type=Path, help="Local model release directory, when supported")
    parser.add_argument("--device", help="Device for methods that support explicit device selection")
    resolution = parser.add_mutually_exclusive_group()
    resolution.add_argument("--target-magnification", type=float, help="Method-specific target magnification (fractional values supported)")
    resolution.add_argument("--mpp", type=float, help="Compatibility override: fixed physical micrometres per pixel")
    parser.add_argument("--min-area", type=int, help="Vector export only: minimum component area in pixels")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="Method parameter override; repeatable")
    parser.add_argument("--workers", type=int, choices=(1,), default=1,
                        help="One process per configuration")
    parser.add_argument("--warmup-slides", type=int, choices=(0,), default=0,
                        help="Compatibility option; warm-up is disabled")
    parser.add_argument("--path-column", default="path")
    parser.add_argument("--slide-order", choices=SLIDE_ORDERS, default="smallest-first")
    parser.add_argument("--wsi-reader", choices=("auto", "openslide", "tifffile"))
    parser.add_argument("--hash-inputs", action="store_true", help="SHA-256 hash all input slides before inference")
    parser.add_argument("--model-artifact", type=Path, action="append", default=[], help="Record a declared model file checksum; repeatable")
    parser.add_argument("--require-loaded-model-identity", action="store_true", help="Opt in to full loaded PyTorch state hashing and require verification")
    parser.add_argument("--benchmark", action="store_true", help="Collect raw scientific timings, memory and execution provenance; no aggregation")
    parser.add_argument("--profiling", "--profiling-mode", choices=("standard", "detailed"), default=None,
                        help="Benchmark only. Standard: call boundaries and initialization only; detailed: synchronize individual measured phases")
    parser.add_argument("--dry-run", action="store_true", help="Validate without constructing models or writing outputs")
    return parser


def _load_images(args: argparse.Namespace) -> list[Path]:
    if args.image is None:
        return load_dataset(args.dataset, path_column=args.path_column, slide_order=args.slide_order)
    image = args.image.expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(f"WSI does not exist: {image}")
    if image.suffix.casefold() not in SUPPORTED_WSI_SUFFIXES:
        raise ValueError(f"Unsupported WSI file: {image}")
    return [image]


def _parameters(args: argparse.Namespace, target: object) -> dict:
    """Resolve CLI overrides for the selected constructor."""
    params = _normalise_params(_parse_set(args.set))
    explicit = {key: getattr(args, key) for key in ("mpp", "target_magnification", "min_area", "device")
                if getattr(args, key) is not None}
    if explicit.keys() & params.keys():
        duplicate = ", ".join(sorted(explicit.keys() & params.keys()))
        raise ValueError(f"Conflicting CLI overrides for: {duplicate}")
    if "device" in explicit and not (
        args.method in TRIDENT_MODEL_IDS or
        (isinstance(target, type) and "device" in inspect.signature(target).parameters)
    ):
        raise ValueError(f"{args.method} does not support --device.")
    params.update(explicit)
    checkpoint = getattr(args, "checkpoint_path", None)
    model_dir = getattr(args, "model_dir", None)
    if checkpoint is not None:
        key = "checkpoint_path"
        if args.method in ("cx-tissue-seg", "cx-tissue-seg-native", "nki-all-stains", "nki-all-stains-native"):
            key = "model_path"
        if key in params:
            raise ValueError(f"Specify {key} only once.")
        params[key] = str(checkpoint.expanduser().resolve())
    if model_dir is not None:
        if "model_dir" in params:
            raise ValueError("Specify model_dir only once.")
        params["model_dir"] = str(model_dir.expanduser().resolve())
    if args.method == "trident-cpg" and "checkpoint_path" not in params and os.environ.get("CPG_MODEL_PATH"):
        params["checkpoint_path"] = str(Path(os.environ["CPG_MODEL_PATH"]).expanduser().resolve())
    if args.method in ("rtlucassen", "rtlucassen-original", "rtlucassen-v2",
                       "trident-rtlucassen", "trident-rtlucassen-v2"):
        if not any(params.get(key) is not None for key in ("mpp", "target_mag", "resolution_policy")):
            params["resolution_policy"] = "physical"
    if "mpp" in params and params["mpp"] is not None:
        mpp = params["mpp"]
        if isinstance(mpp, bool) or not isinstance(mpp, (int, float)) or not math.isfinite(mpp) or mpp <= 0:
            raise ValueError("mpp must be positive and finite.")
    if "min_area" in params and params["min_area"] is not None:
        area = params["min_area"]
        if isinstance(area, bool) or not isinstance(area, int) or area < 0:
            raise ValueError("min_area must be a nonnegative integer.")
    if args.method == "fesi-basic":
        if params.get("improved", False) is not False:
            raise ValueError("fesi-basic always uses improved=false.")
        params["improved"] = False
    if args.method in ("atlaspatch-sam2", "atlaspatch-sam2-native"):
        _validate_atlas_params(params)
    _validate_constructor(target, params, args.method)
    return params


def _execute(args: argparse.Namespace) -> None:
    if not args.benchmark and (args.profiling is not None or args.hash_inputs or args.model_artifact or args.require_loaded_model_identity):
        raise ValueError("Profiling and detailed provenance options require --benchmark.")
    args.profiling = (args.profiling or "standard") if args.benchmark else None
    images = _load_images(args)
    if args.wsi_reader is not None:
        os.environ["WSI_READER"] = args.wsi_reader
    output_dir = (args.output_dir or Path("outputs/benchmark" if args.benchmark else "outputs/inference")).expanduser().resolve()
    # Resolve paths before redirecting container HOME.
    if args.dataset is not None:
        args.dataset = args.dataset.expanduser().resolve()
    if args.image is not None:
        args.image = args.image.expanduser().resolve()
    args.model_artifact = [path.expanduser().resolve() for path in args.model_artifact]
    from contextlib import nullcontext
    from segmenteer.cli.runtime import inference_environment
    with (nullcontext() if args.dry_run else inference_environment(output_dir)):
        _run_inference(args, images, output_dir)


def _run_inference(args, images, output_dir):
    target = get_class(args.method)
    params = _parameters(args, target)
    _validate_output_policy(args.method, params, args.output_format)
    if args.dry_run:
        print(json.dumps({"method": args.method, "params": params,
                          "slides": len(images), "output_dir": str(output_dir),
                          "output_format": args.output_format,
                          "warmup_slides": args.warmup_slides, "benchmark": args.benchmark, "profiling_mode": args.profiling}, indent=2, default=str))
        return

    from segmenteer.benchmark.checkpoint_workflow import run_checkpoint_inference
    from segmenteer.benchmark.console import BenchmarkReporter

    reporter = BenchmarkReporter()
    context = {
        "Mode": f"Benchmark ({args.profiling})" if args.benchmark else "Inference (unmeasured)",
        "Method": args.method,
        "Dataset" if args.dataset else "Image": args.dataset or args.image,
        "Output": output_dir,
        "Format": args.output_format,
        "Device": params.get("device") or "method default",
        "Resolution": (f"{params['target_magnification']:g}x (requested)" if params.get("target_magnification") is not None
                       else f"{params['mpp']:g} MPP (requested)" if params.get("mpp") is not None
                       else "method default"),
    }
    if (args.method == "slidesegmenter-native" and params.get("mpp") is None
            and params.get("resolution_policy", "physical") != "scanner_relative"):
        context["Resolution"] = "1.25x nominal (8 MPP)"
    reporter.print_dataset_header(1, len(images), context=context)
    defaults = _constructor_defaults(target, args.method) if args.benchmark else {}
    segmenter = _make_segmenter(target, params, args.method)
    segmenter._prediction_options = {"method": args.method, "explicit_parameters": params}
    segmenter._inference_provenance = {
        "method": args.method, "explicit_parameters": params,
        "constructor_defaults": defaults, "dataset": str(args.dataset) if args.dataset else None,
        "image": str(args.image) if args.image else None, "path_column": args.path_column,
        "slide_order": args.slide_order, "requested_reader": args.wsi_reader,
        "output_dir": str(output_dir), "workers": args.workers, "profiling_mode": args.profiling,
        "hash_inputs": args.hash_inputs,
        "model_artifacts": [str(p) for p in args.model_artifact],
        "require_loaded_model_identity": args.require_loaded_model_identity,
    } if args.benchmark else None
    run_checkpoint_inference(
        segmenter, images, output_dir=output_dir, output_format=args.output_format,
        benchmark=args.benchmark, profiling_mode=args.profiling,
        reader=os.environ.get("WSI_READER"), reporter=reporter,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    actual = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(actual)
    from segmenteer.benchmark.termination import InferenceInterrupted
    try:
        if not args.dry_run:
            from segmenteer.cli.runtime import dispatch_isolated, prepare_if_needed
            prepare_if_needed(args.method, actual, args.device)
            dispatch_isolated(args.method, actual)
        _execute(args)
    except InferenceInterrupted as exc:
        parser.exit(128 + exc.signum, f"{exc}\n")
    except (ValueError, FileNotFoundError, NotADirectoryError, ImportError, TypeError) as exc:
        parser.error(str(exc))
