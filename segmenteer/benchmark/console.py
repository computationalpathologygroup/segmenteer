from __future__ import annotations
from pathlib import Path
import os
import time
from datetime import datetime
from threading import Event, Lock, Thread
from rich.text import Text
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from collections import Counter
from rich import box
from rich.console import Console
from rich.table import Table
from rich.theme import Theme

_THEME = Theme({"header": "bold cyan"})


def _literal(value: object) -> str:
    # Escape terminal controls; render event text without markup.
    return "".join(c if c.isprintable() else repr(c)[1:-1] for c in str(value))


def _line(console: Console, message: str, *, style: str = "") -> None:
    message = _literal(message)
    if console.is_terminal and not os.environ.get("SLURM_JOB_ID"):
        console.print(Text(message, style=style), soft_wrap=True, highlight=False)
    else:
        # Disable wrapping and terminal styling for append-only scheduler logs.
        console.file.write(message + "\n")
        console.file.flush()


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{sec:02d}"


class BenchmarkReporter:
    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(theme=_THEME)
        self.header_printed = False

    def print_dataset_header(self, n_methods: int, n_images: int, *,
                             context: dict | None = None) -> None:
        if self.header_printed:
            return
        self.header_printed = True
        _line(self.console, "SEGMENTEER | Tissue segmentation", style="bold cyan")
        _line(self.console, f"Started      : {_timestamp()}")
        for name, value in (context or {}).items():
            _line(self.console, f"{name:<12} : {value}")
        _line(self.console, f"Slides       : {n_images} | Configurations: {n_methods} | Runs: {n_images * n_methods}")
        _line(self.console, "-" * 72, style="dim")

    def print_failure(self, slide: str, method: str, error: str) -> None:
        _line(self.console, f"{_timestamp()} ERROR | {slide} | {method} | {error}", style="red")

    @staticmethod
    def _summary_metric(row: dict, name: str, compact: bool) -> str:
        mean = row.get(f"{name}_mean")
        std = row.get(f"{name}_std")
        if mean is None:
            return "N/A"
        precision = 6 if mean < 0.001 else 3
        mean_text = f"{mean:.{precision}f}"
        if std is None:
            return f"{mean_text}(—)" if compact else f"{mean_text} ± —"
        sd_text = f"{std:.{precision}f}"
        return f"{mean_text}({sd_text})" if compact else f"{mean_text} ± {sd_text}"

    def print_summary(
        self, summaries: list[dict], *, expected_slides: int | None = None
    ) -> None:
        compact = self.console.width < 118
        table = Table(
            title="Benchmark by method · mean and sample SD",
            box=box.SIMPLE if compact else box.ROUNDED,
            border_style="cyan",
            show_edge=not compact,
        )
        table.add_column(
            "Method",
            style="bold",
            overflow="ellipsis",
            no_wrap=True,
            max_width=29 if compact else None,
        )
        if not compact:
            table.add_column("Config", style="dim", no_wrap=True)
        table.add_column("N", justify="right", no_wrap=True)
        table.add_column("Init s", justify="right", no_wrap=True)
        table.add_column("Seg s*", justify="right", no_wrap=True)
        table.add_column("Total s", justify="right", no_wrap=True)
        if not compact:
            table.add_column("s/native Mpx", justify="right", no_wrap=True)
        if not summaries:
            self.console.print(
                "[yellow]No completed predictions with valid benchmark records.[/yellow]"
            )
            return
        name_counts = Counter(row["segmentation_method"] for row in summaries)
        for row in summaries:
            config = (
                row["run_id"].rsplit("__cfg=", 1)[-1]
                if "__cfg=" in row["run_id"]
                else row["run_id"]
            )
            values = [
                (
                    f"[{config[:6]}] {row['segmentation_method']}"
                    if compact and name_counts[row["segmentation_method"]] > 1
                    else str(row["segmentation_method"])
                ),
                *([config[:10]] if not compact else []),
                f"{row['n_slides']}/{expected_slides}"
                if expected_slides is not None
                else str(row["n_slides"]),
                self._summary_metric(row, "initialization_time_s", compact),
                self._summary_metric(row, "segmentation_without_initialization_time_s", compact),
                self._summary_metric(row, "total_processing_time_s", compact),
                *(
                    [self._summary_metric(row, "segmentation_seconds_per_native_megapixel", compact)]
                    if not compact
                    else []
                ),
            ]
            table.add_row(*values)
        self.console.print(table)
        self.console.print(
            "[dim]Values: mean (SD) in compact view, mean ± SD in wide view. — = one sample. Initialization samples are per worker, not per slide. *Seg s excludes instrumented setup. See benchmark_summary.csv for sample counts and native-Mpx rates.[/dim]"
        )

    def print_saved(self, output_dir: Path | str, files: list[str]) -> None:
        _line(self.console, f"{_timestamp()} OUTPUT | {Path(output_dir)}", style="cyan")
        for item in files:
            _line(self.console, f"  {item}")


class BenchmarkProgress:
    """Report operational progress independently of benchmark measurements."""

    def __init__(self, *, slides: int, methods: int,
                 console: Console | None = None, interactive: bool = True,
                 heartbeat_seconds: float = 30.0) -> None:
        self.console = console or Console()
        self.slides = slides
        self.methods = methods
        self.total = slides * methods
        self.completed = self.saved = self.reused = self.failed = 0
        self.started_at = time.monotonic()
        self.interactive = bool(interactive and self.console.is_terminal
                                and not os.environ.get("SLURM_JOB_ID"))
        self.worker_label = os.environ.get("SEGMENTEER_WORKER_LABEL", "").strip()
        self._progress = None
        self._task_id = None
        self._active = None
        self._phase = None
        self._phase_started = None
        self._lock = Lock()
        self._stop = Event()
        self._thread = None
        self._heartbeat_seconds = heartbeat_seconds

    def _event(self, status: str, message: str, style: str = "") -> None:
        prefix = f"{self.worker_label} | " if self.worker_label else ""
        _line(self.console, f"{_timestamp()} {prefix}{status:<9} | {message}", style=style)

    def __enter__(self):
        if self.interactive:
            self._progress = Progress(
                SpinnerColumn(), TextColumn("[bold cyan]Segmenting[/bold cyan]"),
                BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
                TimeRemainingColumn(), TextColumn("{task.fields[detail]}", markup=False),
                console=self.console, refresh_per_second=4, transient=True,
            )
            self._progress.start()
            self._task_id = self._progress.add_task(
                "Segmenting", total=self.total, detail="Preparing")
        elif self._heartbeat_seconds > 0:
            self._thread = Thread(target=self._heartbeat, name="segmenteer-progress", daemon=True)
            self._thread.start()
        return self

    def _heartbeat(self) -> None:
        # Report outstanding calls without inspecting or synchronizing the model.
        while not self._stop.wait(self._heartbeat_seconds):
            with self._lock:
                if self._active is not None:
                    label, started = self._active
                    elapsed = time.monotonic() - started
                    if elapsed >= self._heartbeat_seconds:
                        phase = f" | phase {self._phase}" if self._phase else ""
                        self._event("RUNNING", f"{label} | wall {_duration(elapsed)} (not yet returned){phase}")

    def begin_slide(self, *, slide_index: int, slide: str) -> None:
        if self.interactive:
            self._progress.update(self._task_id,
                detail=f"Opening {slide_index}/{self.slides}: {_literal(slide)}", refresh=True)

    def begin_method(self, *, slide_index: int, slide: str,
                     method_index: int, method: str) -> None:
        label = f"slide {slide_index}/{self.slides} | {slide}"
        if self.methods > 1:
            label += f" | config {method_index}/{self.methods}"
        label += f" | {method}"
        with self._lock:
            self._active = (label, time.monotonic())
            self._phase = "checkpoint lookup"
            self._phase_started = self._active[1]
            self._event("START", label, "cyan")
        if self.interactive:
            self._progress.update(self._task_id, detail=_literal(label), refresh=True)

    def _finish_phase(self, now):
        if self._active and self._phase_started is not None and now - self._phase_started >= 30:
            self._event("SLOW PHASE", f"{self._active[0]} | {self._phase} | wall {_duration(now - self._phase_started)}")

    def set_phase(self, phase):
        """Identify slow operational phases without modifying scientific records."""
        with self._lock:
            now = time.monotonic()
            self._finish_phase(now)
            self._phase = phase
            self._phase_started = now

    def advance(self, *, reused: bool = False, failed: bool = False,
                method: str = "", slide_index: int = 0, method_index: int = 0) -> None:
        with self._lock:
            now = time.monotonic()
            self._finish_phase(now)
            self._phase = self._phase_started = None
            label, start = self._active or (f"slide {slide_index}/{self.slides} | {method}", now)
            self._active = None
            self.completed += 1
            if reused:
                self.reused += 1
            elif failed:
                self.failed += 1
            else:
                self.saved += 1
            elapsed = max(0.0, now - self.started_at)
            remaining = elapsed / self.completed * max(0, self.total - self.completed)
            status = "REUSED" if reused else "FAILED" if failed else "SAVED"
            percent = self.completed / self.total if self.total else 0
            # Operational elapsed time includes resume checks, inference and persistence; it is not an algorithm metric.
            self._event(status, f"{label} | wall {_duration(max(0, now - start))} | "
                        f"{self.completed}/{self.total} ({percent:.1%}) | ETA ~{_duration(remaining)}",
                        "red" if failed else "dim" if reused else "green")
        if self.interactive:
            self._progress.update(self._task_id, advance=1,
                detail=f"Saved {self.saved} | Reused {self.reused} | Failed {self.failed}", refresh=True)

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        if self._progress is not None:
            self._progress.stop()
        elapsed = max(0.0, time.monotonic() - self.started_at)
        if exc_type is not None or self.completed < self.total:
            status = "INCOMPLETE"
        elif self.failed and self.failed == self.completed:
            status = "FAILED"
        elif self.failed:
            status = "COMPLETED WITH FAILURES"
        else:
            status = "COMPLETED"
        _line(self.console, "-" * 72, style="dim")
        self._event("SUMMARY", f"{status} | {self.completed}/{self.total} runs | "
                    f"saved {self.saved} | reused {self.reused} | failed {self.failed} | "
                    f"wall {_duration(elapsed)}",
                    "green" if status == "COMPLETED" else "yellow")
        return False
