"""Transparent GPU (CuPy / CUDA) and CPU (NumPy) raw-tensor backend + VRAM/latency profiler."""
import time
from contextlib import contextmanager
import numpy as np

try:
    import cupy as cp
    _ = cp.zeros((1,), dtype=cp.float32)
    HAS_CUPY = True
except Exception:
    cp = None
    HAS_CUPY = False


class TensorBackend:
    """
    Unified NumPy/CuPy raw-tensor interface (`xp`) so all forward passes,
    analytical backward passes, SVD orthogonal projections, and Fisher calculations
    execute natively on NVIDIA RTX 4090 CUDA when CuPy is installed, and fall back
    automatically to CPU NumPy otherwise.
    """

    def __init__(self, prefer_gpu: bool = True, dtype=np.float32):
        self.use_gpu = bool(prefer_gpu and HAS_CUPY)
        self.xp = cp if self.use_gpu else np
        self.np_dtype = np.float32 if dtype == np.float32 else np.float64
        self.dtype = self.xp.float32 if dtype == np.float32 else self.xp.float64
        self._peak_vram_mb = 0.0
        self.profile_history = []

    def array(self, data):
        return self.xp.asarray(data, dtype=self.dtype)

    def int_array(self, data):
        return self.xp.asarray(data, dtype=self.xp.int64)

    def zeros(self, shape):
        return self.xp.zeros(shape, dtype=self.dtype)

    def ones(self, shape):
        return self.xp.ones(shape, dtype=self.dtype)

    def copy(self, arr):
        return arr.copy()

    def to_cpu(self, arr) -> np.ndarray:
        if self.use_gpu and hasattr(arr, "get"):
            return arr.get()
        return np.asarray(arr)

    def sync(self):
        if self.use_gpu:
            cp.cuda.Stream.null.synchronize()

    def vram_usage_mb(self) -> dict:
        """Returns current GPU VRAM pool and device memory statistics in MB."""
        if not self.use_gpu:
            return {"allocated_mb": 0.0, "pool_total_mb": 0.0, "driver_used_mb": 0.0}
        pool = cp.get_default_memory_pool()
        free_b, total_b = cp.cuda.runtime.memGetInfo()
        alloc_mb = pool.used_bytes() / (1024.0 ** 2)
        pool_mb = pool.total_bytes() / (1024.0 ** 2)
        driver_used_mb = (total_b - free_b) / (1024.0 ** 2)
        self._peak_vram_mb = max(self._peak_vram_mb, alloc_mb)
        return {
            "allocated_mb": round(alloc_mb, 3),
            "pool_total_mb": round(pool_mb, 3),
            "driver_used_mb": round(driver_used_mb, 3),
        }

    def reset_peak_vram(self):
        if self.use_gpu:
            pool = cp.get_default_memory_pool()
            self._peak_vram_mb = pool.used_bytes() / (1024.0 ** 2)
        else:
            self._peak_vram_mb = 0.0

    def peak_vram_mb(self) -> float:
        if self.use_gpu:
            self.vram_usage_mb()
        return round(self._peak_vram_mb, 3)

    @contextmanager
    def profile(self, name: str):
        """Profiles wall-clock latency (synchronized on CUDA) and peak VRAM."""
        self.sync()
        before = self.vram_usage_mb()["allocated_mb"]
        t0 = time.perf_counter()
        yield
        self.sync()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        after = self.vram_usage_mb()["allocated_mb"]
        record = {
            "stage": name,
            "elapsed_ms": round(elapsed_ms, 3),
            "vram_after_mb": round(after, 3),
            "vram_delta_mb": round(after - before, 3),
            "peak_vram_mb": self.peak_vram_mb(),
        }
        self.profile_history.append(record)

    def device_info(self) -> dict:
        if self.use_gpu:
            dev = cp.cuda.Device()
            props = cp.cuda.runtime.getDeviceProperties(dev.id)
            free_b, total_b = cp.cuda.runtime.memGetInfo()
            vram = self.vram_usage_mb()
            return {
                "backend": "cupy_cuda",
                "device_name": props["name"].decode("utf-8"),
                "vram_free_gb": round(free_b / (1024 ** 3), 2),
                "vram_total_gb": round(total_b / (1024 ** 3), 2),
                "vram_allocated_mb": vram["allocated_mb"],
                "peak_vram_mb": self.peak_vram_mb(),
                "compute_capability": f"{props['major']}.{props['minor']}",
            }
        return {
            "backend": "numpy_cpu",
            "device_name": "CPU (install cupy-cuda12x[ctk] for RTX 4090 CUDA)",
            "vram_free_gb": 0.0,
            "vram_total_gb": 0.0,
            "vram_allocated_mb": 0.0,
            "peak_vram_mb": 0.0,
            "compute_capability": "N/A",
        }
