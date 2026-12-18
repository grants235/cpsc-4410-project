from threading import Thread, Event
from time import perf_counter
import psutil


class Bench(dict):
    def run(self, name, fn, *args):
        proc = psutil.Process()
        stop = Event()

        def sample():
            while True:
                self["peak_rss"] = max(self.get("peak_rss", 0), proc.memory_info().rss)
                if stop.wait(0.01):
                    return

        thread = Thread(target=sample)
        thread.start()
        start = perf_counter()
        try:
            return fn(*args)
        finally:
            self[name] = perf_counter() - start
            stop.set()
            thread.join()
