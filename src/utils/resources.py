"""Lightweight GPU, host RAM, CPU, and wall-clock resource tracking."""

import os
import resource
import sys
import time
from pathlib import Path
from typing import Dict, Optional

import torch


def _cpu_seconds() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return float(usage.ru_utime + usage.ru_stime)


def _peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes
    divisor = 1024**3 if sys.platform == "darwin" else 1024**2
    return float(rss) / divisor


def _current_rss_gb() -> Optional[float]:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024**2
    except OSError:
        pass
    return _peak_rss_gb()


def _gpu_name(device) -> str:
    if not torch.cuda.is_available():
        return "cpu"
    idx = 0
    if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None:
        idx = device.index
    try:
        return str(torch.cuda.get_device_name(idx))
    except Exception:
        return "cuda"


class ResourceTracker:
    """Measure GPU memory, host RAM, CPU time, and wall time over a block."""

    def __init__(self, device=None):
        self.device = device
        self._start_wall: Optional[float] = None
        self._start_cpu: Optional[float] = None
        self._start_gpu_alloc: Optional[float] = None
        self._start_ram: Optional[float] = None

    def start(self) -> "ResourceTracker":
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            self._start_gpu_alloc = torch.cuda.memory_allocated() / 1024**3
        else:
            self._start_gpu_alloc = None
        self._start_wall = time.perf_counter()
        self._start_cpu = _cpu_seconds()
        self._start_ram = _current_rss_gb()
        return self

    def snapshot(self, checkpoint_path: Optional[Path] = None, prefix: str = "") -> Dict:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_gpu = torch.cuda.max_memory_allocated() / 1024**3
            peak_reserved = torch.cuda.max_memory_reserved() / 1024**3
            gpu_delta = (
                max(0.0, peak_gpu - self._start_gpu_alloc)
                if self._start_gpu_alloc is not None
                else None
            )
        else:
            peak_gpu = None
            peak_reserved = None
            gpu_delta = None

        peak_ram = _peak_rss_gb()
        curr_ram = _current_rss_gb()
        ram_delta = (
            max(0.0, curr_ram - self._start_ram)
            if (curr_ram is not None and self._start_ram is not None)
            else None
        )
        wall = (time.perf_counter() - self._start_wall) if self._start_wall is not None else None
        cpu = (_cpu_seconds() - self._start_cpu) if self._start_cpu is not None else None

        stats = {
            f"{prefix}peak_gpu_memory_gb": peak_gpu,
            f"{prefix}peak_gpu_reserved_gb": peak_reserved,
            f"{prefix}gpu_memory_delta_gb": gpu_delta,
            f"{prefix}peak_ram_gb": peak_ram,
            f"{prefix}ram_delta_gb": ram_delta,
            f"{prefix}cpu_seconds": cpu,
            f"{prefix}wall_seconds": wall,
        }
        if not prefix:
            stats["gpu_name"] = _gpu_name(self.device)
            stats["cpu_count"] = os.cpu_count()
            if checkpoint_path is not None:
                p = Path(checkpoint_path)
                stats["checkpoint_size_mb"] = (p.stat().st_size / 1024**2) if p.exists() else None
        return stats
