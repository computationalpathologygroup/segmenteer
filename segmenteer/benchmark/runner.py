from __future__ import annotations
import math
import re
import time
import traceback
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional
from segmenteer.benchmark.resume import fingerprint
from segmenteer.benchmark.slide_identity import validate_unique_slide_stems
from segmenteer.methods.identity import display_name_for_segmenter
from segmenteer.core.base import Segmenter, get_wsi_reader, segmenter_config_dict
from segmenteer.benchmark.profiling import PhaseRecorder, active_recorder, decomposition, DECOMPOSITION_FIELDS
from segmenteer.benchmark.memory import AttemptMemorySampler, ProcessMemoryProbe

if TYPE_CHECKING:
    from segmenteer.benchmark.console import BenchmarkReporter


@dataclass
class BenchmarkResult:
    """Per-attempt prediction, timing and resource measurements.

    PyTorch allocator peaks and sampled process-tree CPU/GPU peaks are distinct.
    ``processed_pixels`` is the output mask size, when known.
    """
    method_name: str
    run_id: str
    geojson: dict
    execution_time: float | None
    seconds_per_pixel: float | None
    image_path: Optional[Path] = None
    segmenter_config: Optional[dict] = None
    native_spacing: Optional[tuple[float, float]] = None
    magnification_used: Optional[str] = None
    error: Optional[str] = None
    native_pixels: int | None = None
    device: str | None = None
    measurement_phase: str | None = None
    reused: bool = False
    prediction_protocol: str | None = None
    initialization_time_s: float | None = None
    algorithm_time_s: float | None = None
    segmentation_call_time_s: float | None = None
    total_processing_time_s: float | None = None
    image_loading_time_s: float | None = None
    preprocessing_time_s: float | None = None
    polygon_conversion_time_s: float | None = None
    serialization_time_s: float | None = None
    postprocessing_time_s: float | None = None
    algorithm_only_time_s: float | None = None
    native_postprocessing_time_s: float | None = None
    output_conversion_time_s: float | None = None
    combined_pipeline_time_s: float | None = None
    unclassified_postprocessing_time_s: float | None = None
    unattributed_time_s: float | None = None
    in_call_initialization_time_s: float | None = None
    timing_decomposition_protocol: str | None = None
    phase_timing_basis: str | None = None
    native_postprocessing_scope: str | None = None
    encoding_time_s: float | None = None
    commit_time_s: float | None = None
    failed_attempt_time_s: float | None = None
    failed_phase: str | None = None
    hardware: dict | None = None
    session_id: str | None = None
    timing_group: str | None = None
    warmup_completed: bool = False
    processed_pixels: int | None = None
    peak_gpu_memory_bytes: int | None = None
    peak_gpu_reserved_bytes: int | None = None
    peak_host_memory_bytes: int | None = None
    compressed_size_bytes: int | None = None
    resolution: dict | None = None
    raw_phase_times_s: dict | None = None
    slide_read_geometry: dict | None = None
    slide_dimensions: tuple[int, int] | None = None
    prediction_shape: tuple[int, int] | None = None
    prediction_file_size_bytes: int | None = None
    cpu_process_time_s: float | None = None
    benchmark_enabled: bool = True
    profiling_mode: str | None = None
    segmentation_without_initialization_time_s: float | None = None
    segmentation_seconds_per_native_megapixel: float | None = None
    host_memory_baseline_bytes: int | None = None
    host_memory_source: str | None = None
    host_memory_samples: int | None = None
    peak_gpu_process_memory_bytes: int | None = None
    gpu_process_memory_baseline_bytes: int | None = None
    gpu_process_memory_source: str | None = None
    gpu_process_memory_samples: int | None = None
    gpu_allocator_memory_source: str | None = None
    memory_sample_interval_s: float | None = None
    total_with_commit_time_s: float | None = None

    @property
    def failed(self) -> bool:
        return self.error is not None


_SKIP_ATTRS = frozenset(
    {"reader", "to_gray_func", "results", "segmenter", "segmenter_func"}
)
_SLUG_RE = re.compile("[^\\w\\-.]")
_MAX_RUN_ID_BYTES = 160
_MOG2_VISIBLE_PARAMS = ("mpp", "history", "var_threshold", "training_frames")


def _slug(value: object) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:g}"
    return _SLUG_RE.sub("", str(value))[:24]


def _bounded_run_id(readable: str, digest: str) -> str:
    suffix = f"__cfg={digest}"
    capacity = _MAX_RUN_ID_BYTES - len(suffix.encode("utf-8"))
    if len(readable.encode("utf-8")) > capacity:
        readable = (
            readable.encode("utf-8")[:capacity]
            .decode("utf-8", errors="ignore")
            .rstrip("._-")
        )
    return f"{readable}{suffix}"


def make_run_id(segmenter: Segmenter, used_ids: set[str] | None = None) -> str:
    base = segmenter.name
    params = segmenter_config_dict(segmenter)["params"]
    if type(segmenter).__name__ == "BackgroundSubtractorMOG2Segmenter":
        params = {key: params[key] for key in _MOG2_VISIBLE_PARAMS if key in params}
    if params:
        param_str = "_".join(
            f"{key.replace('_', '-')}={_slug(value)}"
            for key, value in sorted(params.items())
        )
        readable = f"{base}__{param_str}"
    else:
        readable = base
    digest = fingerprint(segmenter_config_dict(segmenter))[:12]
    candidate = _bounded_run_id(readable, digest)
    if used_ids is None:
        return candidate
    original = candidate
    counter = 2
    while candidate in used_ids:
        candidate = f"{original}_{counter}"
        counter += 1
    used_ids.add(candidate)
    return candidate


def make_run_ids(segmenters: list[Segmenter]) -> list[str]:
    used_ids: set[str] = set()
    seen: dict[str, int] = {}
    result: list[str] = []
    for index, segmenter in enumerate(segmenters, 1):
        key = fingerprint(segmenter_config_dict(segmenter))
        if key in seen:
            raise ValueError(
                f"Duplicate segmentation configuration at positions {seen[key]} and {index}: {segmenter.name}."
            )
        seen[key] = index
        result.append(make_run_id(segmenter, used_ids))
    return result


def describe_magnification_used(segmenter: Segmenter) -> str | None:
    info = getattr(segmenter, '_last_resolution', None)
    if info:
        if 'target_downsample' in info:
            x, y = info['effective_mask_mpp']
            return f"{info['target_downsample']:g}x downsample ({info['resolution_policy']}; mask {x:g} x {y:g} µm/px)"
        spacing = info.get('resolved_mpp')
        if spacing is not None:
            x, y = spacing
            return (f"{info['target_magnification']:g}x ({info['resolution_policy']}; {x:g} x {y:g} µm/px)" if info.get('target_magnification') is not None else f"{x:g} x {y:g} µm/px ({info['resolution_policy']})")
        spacing = info.get('effective_mask_mpp')
        if spacing is not None:
            x, y = spacing
            return (f"{info['target_magnification']:g}x ({info['resolution_policy']}; mask {x:g} x {y:g} µm/px)" if info.get('target_magnification') is not None else f"mask {x:g} x {y:g} µm/px ({info['resolution_policy']})")
    if getattr(segmenter, 'name', '') == 'hsv-virchow':
        return f"{segmenter.downsample:g}x downsample (scanner_relative)"
    requested = getattr(segmenter, 'target_magnification', None)
    if requested is not None:
        return f"{requested:g}x ({getattr(segmenter, 'resolution_policy', 'upstream thumbnail')})"
    target_mag = getattr(segmenter, "target_mag", None)
    if getattr(segmenter, "model_id", "").casefold() == "rtlucassen":
        target_mag = int(target_mag if target_mag is not None else 1.25)
    elif getattr(segmenter, "model_id", "").casefold() == "rtlucassen_v2" and target_mag is None:
        target_mag = 1.25
    if isinstance(target_mag, (int, float)) and (not isinstance(target_mag, bool)):
        target_mag = float(target_mag)
        if math.isfinite(target_mag) and target_mag > 0:
            return f"{target_mag:g}x"
    mpp = getattr(segmenter, "mpp", None)
    if isinstance(mpp, (int, float)) and (not isinstance(mpp, bool)):
        mpp = float(mpp)
        if math.isfinite(mpp) and mpp > 0:
            return f"{mpp:g} µm/px"
    if getattr(segmenter, "name", "") == "atlaspatch_sam2":
        return "AtlasPatch service input scale"
    return None


def _native_spacing_or_none(reader, wsi) -> tuple[float, float] | None:
    try:
        x_mpp, y_mpp = reader.get_mpp(wsi, 0)
        x_mpp, y_mpp = (float(x_mpp), float(y_mpp))
    except Exception:
        return None
    if not all((math.isfinite(value) and value > 0 for value in (x_mpp, y_mpp))):
        return None
    return (x_mpp, y_mpp)


def _native_spacing_from_score(score: dict) -> tuple[float, float] | None:
    raw = score.get("native_spacing_um_per_px")
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        return None
    try:
        values = (float(raw[0]), float(raw[1]))
    except (TypeError, ValueError):
        return None
    return (
        values
        if all((math.isfinite(value) and value > 0 for value in values))
        else None
    )


def _magnification_used_from_config(config: dict) -> str | None:
    params = config.get("params") if isinstance(config, dict) else None
    if not isinstance(params, dict):
        return None
    if str(config.get('class', '')).endswith('.HSVVirchow') and params.get('downsample') == 16:
        return f"{params['downsample']:g}x downsample (scanner_relative)"
    target_mag = params.get("target_magnification") or params.get("target_mag")
    if isinstance(target_mag, (int, float)) and (not isinstance(target_mag, bool)):
        target_mag = float(target_mag)
        if math.isfinite(target_mag) and target_mag > 0:
            return f"{target_mag:g}x"
    mpp = params.get("mpp")
    if isinstance(mpp, (int, float)) and (not isinstance(mpp, bool)):
        mpp = float(mpp)
        if math.isfinite(mpp) and mpp > 0:
            return f"{mpp:g} µm/px"
    class_path = str(config.get("class", ""))
    if class_path.endswith("AtlasPatchSAM2Segmenter"):
        return "AtlasPatch service input scale"
    return None


def _device(segmenter):
    best = getattr(segmenter, '_best_device', None)
    return str(best() if callable(best) else getattr(segmenter, 'device', 'cpu'))


def _hardware(device):
    import platform, os, sys
    from importlib.metadata import version, PackageNotFoundError
    info = {'host': platform.node(), 'cpu': platform.processor() or platform.machine(),
            'python': platform.python_version(), 'threads': os.environ.get('OMP_NUM_THREADS'),
            'reader': os.environ.get('WSI_READER', 'auto')}
    torch = sys.modules.get('torch')
    if torch is not None and (device.startswith('cuda') or device.startswith('mps')):
        info.update(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
        if device.startswith('cuda') and torch.cuda.is_initialized():
            props = torch.cuda.get_device_properties(device)
            info.update(gpu=props.name, gpu_total_bytes=props.total_memory)
    return info


def _torch_for_device(device):
    # Avoid CUDA context initialization during timing: importing PyTorch can affect TensorFlow/ONNX allocations.
    torch = sys.modules.get('torch')
    if torch is None:
        return None
    if device.startswith('cuda') and torch.cuda.is_initialized():
        return torch
    if device.startswith('mps') and hasattr(torch, 'mps') and torch.backends.mps.is_available():
        return torch
    return None


def _sync_accelerator(segmenter: Segmenter) -> None:
    device = _device(segmenter).casefold()
    torch = _torch_for_device(device)
    if torch is None:
        # Other runtimes return host masks; synchronization must not create another runtime context.
        return
    if device.startswith('cuda'):
        torch.cuda.synchronize(device=device)
    elif device.startswith('mps'):
        torch.mps.synchronize()


class BenchmarkRunner:
    def __init__(
        self,
        verbose: bool = True,
        result_callback: Optional[Callable[[BenchmarkResult], None]] = None,
        reporter: Optional[BenchmarkReporter] = None,
        native_masks: bool = True,
        profiling_mode: str = "standard",
        benchmark: bool = True,
    ) -> None:
        self.results: list[BenchmarkResult] = []
        self.verbose = verbose
        self.result_callback = result_callback
        self.reporter = reporter
        self.native_masks = native_masks
        self.benchmark = benchmark
        if profiling_mode not in ("standard", "detailed"):
            raise ValueError(f"Unknown profiling mode: {profiling_mode}")
        self.profiling_mode = profiling_mode
        self._memory_probes = {}
        self.session_ids = set()
        self._hardware_cache = {}
        self._executed_run_ids: set[str] = set()
        self._initialized_objects: set[int] = set()

    def _prediction_protocol(self, segmenter):
        from segmenteer.core.utils import MASK_POLYGONIZATION_PROTOCOL
        protocol = getattr(segmenter, 'prediction_protocol', None)
        if self.native_masks and protocol in (None, MASK_POLYGONIZATION_PROTOCOL):
            return 'native-binary-mask-v1'
        return protocol

    @staticmethod
    def _read_slide_geometry(
        segmenter: Segmenter, image: Path
    ) -> tuple[int | None, tuple[float, float] | None]:
        try:
            reader = getattr(segmenter, "reader", None) or get_wsi_reader()
            wsi = reader.read(str(image))
            if hasattr(reader, 'get_size_and_mpp'):
                try:
                    (width, height), spacing = reader.get_size_and_mpp(wsi)
                    return width * height if width > 0 and height > 0 else None, spacing
                except (ValueError, RuntimeError):
                    pass  # Preserve size reporting even if MPP is unavailable.
            width, height = reader.get_size(wsi, 0)
            area = width * height if width > 0 and height > 0 else None
            return area, _native_spacing_or_none(reader, wsi)
        except Exception:
            return None, None

    def _run_unmeasured(self, segmenter, image, run_id, image_path):
        """Use exactly the same prediction entrypoint, without measurement hooks."""
        from segmenteer.io.mask_store import MaskPrediction
        if hasattr(segmenter, '_last_resolution'):
            segmenter._last_resolution = None
        result = BenchmarkResult(
            method_name=display_name_for_segmenter(segmenter), run_id=run_id,
            geojson={}, execution_time=None, seconds_per_pixel=None,
            image_path=image_path or Path(image),
            segmenter_config=segmenter_config_dict(segmenter),
            prediction_protocol=self._prediction_protocol(segmenter),
            benchmark_enabled=False,
        )
        try:
            with active_recorder(None):
                if self.native_masks:
                    prediction = segmenter.segment_native(image)
                    if not isinstance(prediction, MaskPrediction):
                        raise ValueError("Mask inference must return MaskPrediction; refusing vector fallback.")
                else:
                    prediction = segmenter.segment(image)
            result.geojson = prediction
            result.resolution = getattr(segmenter, '_last_resolution', None)
            result.magnification_used = describe_magnification_used(segmenter)
            if isinstance(prediction, MaskPrediction):
                result.native_spacing = prediction.native_mpp
                result.native_pixels = prediction.native_width * prediction.native_height
                result.processed_pixels = prediction.mask.size
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}"
            if self.reporter:
                self.reporter.print_failure(Path(image).name, result.method_name, str(exc))
            else:
                print(f"FAILED {Path(image).name} · {result.method_name}: {exc}", flush=True)
        self.results.append(result)
        if self.result_callback:
            self.result_callback(result)
        return result

    def run_single(
        self,
        segmenter: Segmenter,
        image: Path,
        *,
        run_id: Optional[str] = None,
        image_path: Optional[Path] = None,
        _index: int = 0,
        _total: int = 0,
        _slide_geometry: tuple[int | None, tuple[float, float] | None] | None = None,
    ) -> BenchmarkResult:
        """Measure the synchronized segmentation call; persist the result via the callback.

        Lazy model setup may occur inside the call. Constructor time, slide
        metadata lookup and output persistence are outside this timer.
        """
        if run_id is None:
            run_id = make_run_id(segmenter)
        if not self.benchmark:
            return self._run_unmeasured(segmenter, image, run_id, image_path)
        phase = (
            "first_call_in_process"
            if run_id not in self._executed_run_ids
            else "subsequent_call_in_process"
        )
        self._executed_run_ids.add(run_id)
        config_before = segmenter_config_dict(segmenter)
        if hasattr(segmenter, '_last_resolution'):
            segmenter._last_resolution = None
        device = _device(segmenter)
        mode = (getattr(segmenter, "_inference_provenance", None) or {}).get("profiling_mode", self.profiling_mode)
        recorder = PhaseRecorder(lambda: _sync_accelerator(segmenter), mode=mode)
        gpu = device.startswith("cuda")
        if gpu not in self._memory_probes:
            self._memory_probes[gpu] = ProcessMemoryProbe(gpu=gpu)
        sampler = AttemptMemorySampler(self._memory_probes[gpu])
        first_use = id(segmenter) not in self._initialized_objects
        self._initialized_objects.add(id(segmenter))
        constructor_time = (
            getattr(segmenter, "_constructor_time_s", None) if first_use else None
        )
        if constructor_time is not None:
            constructor_time = float(constructor_time)
        execution_time = None
        started = None
        cpu_started = cpu_elapsed = None
        try:
            _sync_accelerator(segmenter)
            torch = _torch_for_device(device)
            if gpu and torch is not None:
                torch.cuda.reset_peak_memory_stats(device)
            sampler.start()
            started = time.perf_counter()
            cpu_started = time.process_time()
            with active_recorder(recorder):
                native = getattr(segmenter, 'segment_native', None)
                if self.native_masks:
                    if not callable(native):
                        raise ValueError("This method does not implement native binary mask output.")
                    prediction = native(image)
                else:
                    prediction = segmenter.segment(image)
            _sync_accelerator(segmenter)
            execution_time = time.perf_counter() - started
            cpu_elapsed = time.process_time() - cpu_started
            sampler.stop()
            from segmenteer.io.mask_store import MaskPrediction
            if self.native_masks and not isinstance(prediction, MaskPrediction):
                raise ValueError("Mask inference must return MaskPrediction; refusing vector fallback.")
            if isinstance(prediction, MaskPrediction):
                area = prediction.native_width * prediction.native_height
                spacing = prediction.native_mpp
            else:
                area, spacing = (_slide_geometry if _slide_geometry is not None
                                 else self._read_slide_geometry(segmenter, Path(image)))
            spans = recorder.measurements
            setup = spans.get("model_initialization")
            initialization_time = (
                (constructor_time or 0.0) + (setup or 0.0)
                if constructor_time is not None or setup is not None
                else None
            )
            algorithm_spans = [spans[k] for k in ("algorithm", "algorithm_only") if k in spans]
            algorithm_time = sum(algorithm_spans) if algorithm_spans else None
            post_spans = [spans[k] for k in ("postprocessing", "native_postprocessing", "output_conversion") if k in spans]
            result = BenchmarkResult(
                method_name=display_name_for_segmenter(segmenter),
                run_id=run_id,
                geojson=prediction,
                prediction_protocol=self._prediction_protocol(segmenter),
                execution_time=execution_time,
                segmentation_call_time_s=execution_time,
                seconds_per_pixel=execution_time / area if area else None,
                segmenter_config=config_before,
                image_path=image_path or Path(image),
                native_spacing=spacing,
                resolution=getattr(segmenter, '_last_resolution', None),
                magnification_used=describe_magnification_used(segmenter),
                native_pixels=area,
                device=device,
                measurement_phase=phase,
                initialization_time_s=initialization_time,
                algorithm_time_s=algorithm_time,
                image_loading_time_s=spans.get("image_loading"),
                preprocessing_time_s=spans.get("preprocessing"),
                polygon_conversion_time_s=spans.get("polygon_conversion"),
                postprocessing_time_s=sum(post_spans) if post_spans else None,
                **decomposition(spans, execution_time, mode=mode,
                    no_native_postprocessing=getattr(segmenter, "_native_postprocessing_absent", False)),
            )
        except Exception as exc:
            if started is not None and execution_time is None:
                try:
                    _sync_accelerator(segmenter)
                except Exception:
                    pass  # Preserve original error, including GPU OOM.
                execution_time = time.perf_counter() - started
            if cpu_started is not None and cpu_elapsed is None:
                cpu_elapsed = time.process_time() - cpu_started
            if not sampler.stop_event.is_set():
                sampler.stop()
            error_msg = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
            result = BenchmarkResult(
                method_name=display_name_for_segmenter(segmenter),
                run_id=run_id,
                geojson={"type": "FeatureCollection", "features": []},
                execution_time=execution_time,
                seconds_per_pixel=None,
                segmenter_config=config_before,
                image_path=image_path or Path(image),
                magnification_used=describe_magnification_used(segmenter),
                device=device,
                measurement_phase=phase,
                error=error_msg,
                failed_attempt_time_s=execution_time,
                failed_phase=recorder.failed_phase,
                algorithm_time_s=recorder.measurements.get('algorithm'),
                initialization_time_s=((constructor_time or 0.0) + (recorder.measurements.get('model_initialization') or 0.0)
                                       if constructor_time is not None or 'model_initialization' in recorder.measurements else None),
                image_loading_time_s=recorder.measurements.get('image_loading'),
                preprocessing_time_s=recorder.measurements.get('preprocessing'),
                polygon_conversion_time_s=recorder.measurements.get('polygon_conversion'),
            )
            if self.reporter:
                self.reporter.print_failure(
                    Path(image).name, result.method_name, f"{type(exc).__name__}: {exc}"
                )
            else:
                print(
                    f"FAILED {Path(image).name} · {result.method_name}: {exc}",
                    flush=True,
                )
        finally:
            if not sampler.stop_event.is_set():
                sampler.stop()
        result.profiling_mode = mode
        result.cpu_process_time_s = cpu_elapsed
        result.raw_phase_times_s = dict(recorder.measurements)
        result.slide_read_geometry = recorder.slide_read_geometry
        if recorder.slide_read_geometry is not None:
            width, height = recorder.slide_read_geometry['native_dimensions']
            result.slide_dimensions = (width, height)
            if result.native_pixels is None:
                result.native_pixels = width * height
            if result.native_spacing is None:
                result.native_spacing = recorder.slide_read_geometry['native_mpp']
        if result.failed:
            result.resolution = getattr(segmenter, '_last_resolution', None)
            # Reuse available resolution metadata; no extra WSI decoding on failure.
            if execution_time is not None:
                for name, value in decomposition(recorder.measurements, execution_time, mode=mode,
                        no_native_postprocessing=getattr(segmenter, '_native_postprocessing_absent', False)).items():
                    setattr(result, name, value)
        if hasattr(result.geojson, 'mask'):
            result.slide_dimensions = (result.geojson.native_width, result.geojson.native_height)
            result.prediction_shape = tuple(result.geojson.mask.shape)
        if not result.failed and execution_time is not None:
            result.segmentation_without_initialization_time_s = max(0.0, execution_time - recorder.measurements.get("model_initialization", 0.0))
            if result.native_pixels:
                result.segmentation_seconds_per_native_megapixel = result.segmentation_without_initialization_time_s * 1_000_000 / result.native_pixels
        sampler.apply(result)
        if run_id not in self.session_ids:
            if device not in self._hardware_cache:
                self._hardware_cache[device] = _hardware(device)
            result.hardware = self._hardware_cache[device]
        result.warmup_completed = False
        if hasattr(result.geojson, 'mask'):
            result.processed_pixels = result.geojson.mask.size
        if gpu:
            try:
                torch = _torch_for_device(device)
                if torch is not None:
                    result.peak_gpu_memory_bytes = torch.cuda.max_memory_allocated(device)
                    result.peak_gpu_reserved_bytes = torch.cuda.max_memory_reserved(device)
                    result.gpu_allocator_memory_source = "pytorch_cuda_allocator"
                    if result.failed:
                        if 'NVML_SUCCESS == r INTERNAL ASSERT FAILED' in (result.error or ''):
                            # The allocator assertion may obscure an OOM or NVML/driver failure.
                            # Report already measured counters; never retry inside the timed call.
                            print(f"CUDA DIAGNOSTIC | {Path(image).name} | allocator assertion; "
                                  f"peak allocated={result.peak_gpu_memory_bytes} bytes | "
                                  f"peak reserved={result.peak_gpu_reserved_bytes} bytes | "
                                  "retry in a fresh process; inspect driver/MIG and memory pressure if repeated",
                                  flush=True)
                        torch.cuda.empty_cache()
            except (RuntimeError, ImportError, ValueError):
                pass
        self.results.append(result)
        if self.result_callback:
            self.result_callback(result)
        if not result.failed and result.total_processing_time_s is None:
            result.total_processing_time_s = result.segmentation_call_time_s
        return result

    def run_multiple(
        self, segmenters: list[Segmenter], image: Path
    ) -> list[BenchmarkResult]:
        run_ids = make_run_ids(segmenters)
        return [
            self.run_single(segmenter, image, run_id=run_id, image_path=Path(image))
            for segmenter, run_id in zip(segmenters, run_ids)
        ]

    @staticmethod
    def _result_from_resumed_artifact(
        artifact,
        *,
        image_path: Path,
        expected_config: dict,
        expected_method_name: str,
        run_id: str,
    ) -> BenchmarkResult:
        timing = artifact.timing
        speed = timing.get("seconds_per_native_megapixel")
        spacing = timing.get("native_spacing_um_per_px")
        return BenchmarkResult(
            method_name=expected_method_name,
            run_id=run_id,
            geojson=artifact.geojson,
            execution_time=timing.get("segmentation_call_time_s"),
            segmentation_call_time_s=timing.get("segmentation_call_time_s"),
            seconds_per_pixel=speed / 1000000 if speed is not None else None,
            segmenter_config=expected_config,
            image_path=image_path,
            native_spacing=tuple(spacing) if spacing else None,
            resolution=timing.get("resolution"),
            magnification_used=timing.get("magnification_used")
            or _magnification_used_from_config(expected_config),
            native_pixels=timing.get("native_pixels"),
            device=timing.get("device"),
            measurement_phase=timing.get("measurement_phase"),
            reused=True,
            benchmark_enabled=timing.get("benchmark_enabled", True),
            prediction_protocol=timing.get("prediction_protocol"),
            **{
                field: timing.get(field)
                for field in (
                    "initialization_time_s",
                    "algorithm_time_s",
                    "total_processing_time_s",
                    "image_loading_time_s",
                    "preprocessing_time_s",
                    "polygon_conversion_time_s",
                    "postprocessing_time_s",
                    *DECOMPOSITION_FIELDS,
                    "serialization_time_s",
                    "profiling_mode",
                    "segmentation_without_initialization_time_s",
                    "segmentation_seconds_per_native_megapixel",
                    "peak_host_memory_bytes", "host_memory_baseline_bytes",
                    "host_memory_source", "host_memory_samples",
                    "peak_gpu_memory_bytes", "peak_gpu_reserved_bytes",
                    "gpu_allocator_memory_source", "peak_gpu_process_memory_bytes",
                    "gpu_process_memory_baseline_bytes", "gpu_process_memory_source",
                    "gpu_process_memory_samples", "memory_sample_interval_s",
                    "commit_time_s", "total_with_commit_time_s",
                )
            },
        )

    def run_dataset(
        self,
        segmenters: list[Segmenter],
        images: list[Path],
        *,
        resume_store=None,
        run_ids: list[str] | None = None,
        retain_geometries: bool = True,
        warmup_slides: int = 0,
        stop_requested: Callable[[], None] | None = None,
        before_inference: Callable[[str], None] | None = None,
    ) -> dict[Path, list[BenchmarkResult]]:
        validate_unique_slide_stems(images, context="benchmark runner")
        if self.reporter:
            self.reporter.print_dataset_header(len(segmenters), len(images))
        if run_ids is None:
            run_ids = make_run_ids(segmenters)
        elif len(run_ids) != len(segmenters) or len(set(run_ids)) != len(run_ids):
            raise ValueError("run_ids must contain one unique ID per segmenter")
        configs = {
            run_id: segmenter_config_dict(segmenter)
            for segmenter, run_id in zip(segmenters, run_ids)
        }
        if resume_store is not None:
            resume_store.prepare(configs)
        if warmup_slides:
            raise ValueError('Warm-up inference is disabled')
        from segmenteer.benchmark.console import BenchmarkProgress

        all_results: dict[Path, list[BenchmarkResult]] = {}
        progress_console = self.reporter.console if self.reporter else None
        with BenchmarkProgress(
            slides=len(images),
            methods=len(segmenters),
            console=progress_console,
            interactive=self.reporter is not None,
        ) as progress:
            for image_index, image in enumerate(images, 1):
                image = Path(image)
                progress.begin_slide(slide_index=image_index, slide=image.name)
                image_results: list[BenchmarkResult] = []
                for method_index, (segmenter, run_id) in enumerate(
                    zip(segmenters, run_ids), 1
                ):
                    if stop_requested is not None:
                        stop_requested()
                    expected_config = configs[run_id]
                    display_name = display_name_for_segmenter(segmenter)
                    progress.begin_method(
                        slide_index=image_index,
                        slide=image.name,
                        method_index=method_index,
                        method=display_name,
                    )
                    if resume_store is not None:
                        artifact, reason = resume_store.load_completed(
                            run_id=run_id,
                            image_path=image,
                            expected_config=expected_config,
                            expected_method_name=display_name,
                            retain_geometry=retain_geometries,
                            expected_prediction_protocol=self._prediction_protocol(segmenter),
                            expected_benchmark=self.benchmark,
                            expected_profiling_mode=(getattr(segmenter, "_inference_provenance", None) or {}).get("profiling_mode", self.profiling_mode),
                        )
                        if artifact is not None:
                            result = self._result_from_resumed_artifact(
                                artifact,
                                image_path=image,
                                expected_config=expected_config,
                                expected_method_name=display_name,
                                run_id=run_id,
                            )
                            self.results.append(result)
                            if not retain_geometries:
                                result.geojson = {
                                    "type": "FeatureCollection",
                                    "features": [],
                                }
                            image_results.append(result)
                            progress.advance(
                                reused=True,
                                method=display_name,
                                slide_index=image_index,
                                method_index=method_index,
                            )
                            continue
                        if reason == "incompatible measurement mode":
                            raise ValueError("Existing prediction has incompatible measurement mode; select a new --output-dir.")
                        if reason != "not yet written":
                            resume_store.discard_partial(run_id, image.stem)
                    if before_inference is not None:
                        before_inference(run_id)
                    progress.set_phase("inference and measurement")
                    callback = self.result_callback
                    has_phase_callback = hasattr(callback, 'phase_callback')
                    previous_phase_callback = callback.phase_callback if has_phase_callback else None
                    if has_phase_callback:
                        callback.phase_callback = progress.set_phase
                    try:
                        result = self.run_single(
                            segmenter, image, run_id=run_id, image_path=image,
                            _index=method_index, _total=len(segmenters),
                        )
                    finally:
                        if has_phase_callback:
                            callback.phase_callback = previous_phase_callback
                    if not retain_geometries:
                        result.geojson = {"type": "FeatureCollection", "features": []}
                    image_results.append(result)
                    progress.advance(
                        failed=result.failed,
                        method=display_name,
                        slide_index=image_index,
                        method_index=method_index,
                    )
                all_results[image] = image_results
                if stop_requested is not None:
                    stop_requested()
        return all_results

    def clear_results(self) -> None:
        self.results = []
