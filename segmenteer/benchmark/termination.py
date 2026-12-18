"""Stop between attempts on SIGTERM/SIGINT; never checkpoint in a signal handler."""
from contextlib import contextmanager
import signal
import threading


class InferenceInterrupted(InterruptedError):
    def __init__(self, signum):
        self.signum = signum
        super().__init__(f"Received {signal.Signals(signum).name}; stopping at an attempt boundary")


@contextmanager
def deferred_termination():
    requested = None
    previous = {}

    def handler(signum, frame):
        nonlocal requested
        if requested is None:
            requested = signum

    def check():
        if requested is not None:
            raise InferenceInterrupted(requested)

    try:
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
                previous[sig] = signal.signal(sig, handler)
        yield check
    finally:
        for sig, old in previous.items():
            signal.signal(sig, old)
