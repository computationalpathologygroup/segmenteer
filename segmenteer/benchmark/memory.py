"""Best-effort per-call process-tree memory sampling; no accelerator creation.

RSS counts shared pages in each process. Sampled peaks are lower bounds on
instantaneous peaks, not lifetime high-water marks or exclusive memory usage.
NVML measures driver-accounted process allocations, not just PyTorch tensors.
"""
from __future__ import annotations

import atexit
import os
import threading

SAMPLE_INTERVAL_S = 0.1


class ProcessMemoryProbe:
    """Reuse process and NVML handles across attempts in one worker."""

    def __init__(self, *, gpu: bool = False):
        self.process = None
        self.psutil = None
        self.nvml = None
        self.handles = []
        try:
            import psutil
            self.psutil = psutil
            self.process = psutil.Process()
        except Exception:
            pass
        if gpu:
            try:
                import pynvml as nvml
                nvml.nvmlInit()
                atexit.register(nvml.nvmlShutdown)
                handles = []
                for index in range(nvml.nvmlDeviceGetCount()):
                    handle = nvml.nvmlDeviceGetHandleByIndex(index)
                    try:
                        mig = nvml.nvmlDeviceGetMigMode(handle)[0] == 1
                    except nvml.NVMLError_NotSupported:
                        mig = False
                    if mig:
                        for j in range(nvml.nvmlDeviceGetMaxMigDeviceCount(handle)):
                            try:
                                handles.append(nvml.nvmlDeviceGetMigDeviceHandleByIndex(handle, j))
                            except nvml.NVMLError_NotFound:
                                continue
                    else:
                        handles.append(handle)
                self.handles = handles
                self.nvml = nvml
            except Exception:
                # Drivers, permissions and optional bindings differ by platform.
                self.nvml = None

    def read(self):
        pids = {os.getpid()}
        host = None
        if self.process is not None:
            try:
                children = self.process.children(recursive=True)
                rss = self.process.memory_info().rss
                for child in children:
                    pids.add(child.pid)
                    try:
                        rss += child.memory_info().rss
                    except self.psutil.NoSuchProcess:
                        continue
                host = rss
            except (self.psutil.Error, OSError):
                # Mark incomplete process-tree samples as partial.
                return None, None
        gpu = None
        if self.nvml is not None:
            try:
                total = 0
                matched = False
                for handle in self.handles:
                    per_pid = {}
                    for entry in self.nvml.nvmlDeviceGetComputeRunningProcesses(handle):
                        if entry.pid in pids:
                            used = entry.usedGpuMemory
                            if used is None or not 0 <= used < 2**63:
                                return host, None
                            per_pid[entry.pid] = max(per_pid.get(entry.pid, 0), used)
                            matched = True
                    total += sum(per_pid.values())
                # No matching PID may mean namespace mismatch or no GPU context.
                if matched:
                    gpu = total
            except (self.nvml.NVMLError, OSError):
                pass
        return host, gpu


class AttemptMemorySampler:
    """One sampling window per segmentation call, including lazy setup."""

    def __init__(self, probe, interval=SAMPLE_INTERVAL_S):
        self.probe = probe
        self.interval = interval
        self.stop_event = threading.Event()
        self.thread = None
        self.host_peak = self.gpu_peak = None
        self.host_baseline = self.gpu_baseline = None
        self.host_samples = self.gpu_samples = 0

    def _sample(self):
        try:
            host, gpu = self.probe.read()
        except Exception:
            return
        if host is not None:
            self.host_peak = max(self.host_peak or 0, host)
            self.host_samples += 1
        if gpu is not None:
            self.gpu_peak = max(self.gpu_peak or 0, gpu)
            self.gpu_samples += 1

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            self._sample()

    def start(self):
        self._sample()
        self.host_baseline, self.gpu_baseline = self.host_peak, self.gpu_peak
        if self.probe.process is not None or self.probe.nvml is not None:
            self.thread = threading.Thread(target=self._loop, name='segmenteer-memory', daemon=True)
            try:
                self.thread.start()
            except RuntimeError:
                self.thread = None  # Endpoint samples still work.
        return self

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join()
        self._sample()

    def apply(self, result):
        result.peak_host_memory_bytes = self.host_peak
        result.host_memory_baseline_bytes = self.host_baseline
        result.host_memory_source = 'sampled_process_tree_rss' if self.host_samples else 'unavailable'
        result.host_memory_samples = self.host_samples
        result.peak_gpu_process_memory_bytes = self.gpu_peak
        result.gpu_process_memory_baseline_bytes = self.gpu_baseline
        result.gpu_process_memory_source = 'sampled_nvml_compute_process_tree' if self.gpu_samples and self.probe.process is not None else ('sampled_nvml_parent_process' if self.gpu_samples else 'unavailable')
        result.gpu_process_memory_samples = self.gpu_samples
        result.memory_sample_interval_s = self.interval
