# utils/latency.py
import time
import functools
import logging

logging.basicConfig(level=logging.INFO)

def measure_latency(name):
    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = func(*args, **kwargs)
            elapsed = (time.perf_counter() - start) * 1000
            logging.info(f"[LATENCY] {name}: {elapsed:.1f} ms")
            return result
        return wrapper
    return decorator
