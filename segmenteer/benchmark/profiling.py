from __future__ import annotations
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Callable


@dataclass
class PhaseRecorder:
    """Record exclusive wall-clock phase durations.

    Nested measured intervals are excluded from their parents. Standard mode
    records host wall spans without internal accelerator barriers except for
    initialization. Detailed mode synchronizes each phase for diagnostics.
    """
    synchronize: Callable[[], None]
    measurements: dict[str, float] = field(default_factory=dict)
    _stack: list = field(default_factory=list, init=False)
    failed_phase: str | None = None
    slide_read_geometry: dict | None = None
    mode: str = "detailed"

    def __post_init__(self):
        if self.mode not in ("standard", "detailed"):
            raise ValueError(f"Unknown profiling mode: {self.mode}")

    @contextmanager
    def measure(self, name: str):
        """Measure a phase, retaining elapsed time if it raises."""
        barrier = self.mode == "detailed" or name == "model_initialization"
        if barrier:
            self.synchronize()
        start = time.perf_counter()
        frame = [name, 0.0]
        self._stack.append(frame)
        try:
            yield
            if barrier:
                self.synchronize()
        except BaseException:
            if self.failed_phase is None:
                self.failed_phase = name
            raise
        finally:
            elapsed = time.perf_counter() - start
            self._stack.pop()
            self.measurements[name] = self.measurements.get(name, 0.0) + max(0.0, elapsed - frame[1])
            if self._stack:
                self._stack[-1][1] += elapsed


_ACTIVE: ContextVar[PhaseRecorder | None] = ContextVar(
    "segmenteer_benchmark_phases", default=None
)


@contextmanager
def active_recorder(recorder: PhaseRecorder | None):
    """Bind a recorder to the current execution context."""
    token = _ACTIVE.set(recorder)
    try:
        yield recorder
    finally:
        _ACTIVE.reset(token)


@contextmanager
def measure_phase(name: str):
    """Measure a phase when a recorder is active; otherwise do nothing."""
    recorder = _ACTIVE.get()
    if recorder is None:
        yield
    else:
        with recorder.measure(name):
            yield


def observe_slide_read(**geometry):
    recorder = _ACTIVE.get()
    if recorder is not None:
        if recorder.slide_read_geometry is None or "native_dimensions" in geometry:
            recorder.slide_read_geometry = geometry
        else:
            recorder.slide_read_geometry.update(geometry)


# Report algorithm and postprocessing spans separately.
DECOMPOSITION_PROTOCOL = "exclusive-host-wall-v1"
DECOMPOSITION_DURATIONS = (
    "algorithm_only_time_s", "native_postprocessing_time_s",
    "output_conversion_time_s", "combined_pipeline_time_s",
    "unclassified_postprocessing_time_s", "unattributed_time_s",
    "in_call_initialization_time_s",
)
DECOMPOSITION_FIELDS = (*DECOMPOSITION_DURATIONS, "timing_decomposition_protocol",
                        "phase_timing_basis", "native_postprocessing_scope")


def decomposition(spans, elapsed, *, mode, no_native_postprocessing=False):
    """Partition exclusive observed wall-clock intervals.

    The algorithm interval may include an opaque upstream pipeline. Unobserved phases
    remain null; zero denotes verified absence. Residual time includes uninstrumented
    work and outer synchronization or measurement overhead. Standard mode does not
    guarantee accelerator completion at internal phase boundaries.
    """
    native = spans.get("native_postprocessing")
    scope = ("observed_only" if native is not None and "algorithm" in spans else
             "separated" if native is not None else
             "absent" if no_native_postprocessing else "unknown_or_fused")
    return {
        "timing_decomposition_protocol": DECOMPOSITION_PROTOCOL,
        "phase_timing_basis": "host_wall_with_torch_barriers" if mode == "detailed" else "host_wall",
        "algorithm_only_time_s": spans.get("algorithm_only"),
        "native_postprocessing_time_s": native if native is not None else (0.0 if no_native_postprocessing else None),
        "native_postprocessing_scope": scope,
        "output_conversion_time_s": spans.get("output_conversion"),
        "combined_pipeline_time_s": spans.get("algorithm"),
        "unclassified_postprocessing_time_s": spans.get("postprocessing"),
        "in_call_initialization_time_s": spans.get("model_initialization", 0.0),
        "unattributed_time_s": max(0.0, elapsed - sum(spans.values())),
    }
