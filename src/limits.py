import threading
import time

from .generation import GenerationError


class Budget:
    """Shared by all sessions in this process. Count attempts, including failures."""
    def __init__(self, daily, interval=20):
        self.daily = daily
        self.interval = interval
        self.calls = []
        self.lock = threading.Lock()

    def reserve(self):
        with self.lock:
            now = time.monotonic()
            self.calls = [t for t in self.calls if now - t < 86400]
            if len(self.calls) >= self.daily:
                raise GenerationError("The shared daily request budget is exhausted. Try again tomorrow.")
            if self.calls and now - self.calls[-1] < self.interval:
                raise GenerationError("Please wait 20 seconds between requests and try again.")
            self.calls.append(now)
