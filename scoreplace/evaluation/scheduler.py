"""Resource-aware scheduling of independent training routes."""

import math
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Condition

GIB = 1 << 30
PEAK_GIB = {
    "ethernet": 1.25, "VeriGPU": 2, "isa_npu": 7, "mor1kx": 2.5, "vga_lcd": 2.75,
    "ariane81": 4.5, "bp_fe38": 1.5, "bp_be12": 2, "bp68": 6, "bp_multi": 3.5,
    "bp_multi57": 4, "swerv_wrapper43": 3.5,
}


def cgroups():
    """Process and ancestor limits on a unified Linux cgroup hierarchy."""
    root = Path("/sys/fs/cgroup")
    membership = Path("/proc/self/cgroup")
    if membership.is_file():
        for line in membership.read_text().splitlines():
            if line.startswith("0::"):
                group = root / line[3:].lstrip("/")
                while group != root:
                    yield group
                    group = group.parent


def cpu_slots(threads):
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    cpus = cpus or 1
    for group in cgroups():
        limit = group / "cpu.max"
        if limit.is_file():
            quota, period = limit.read_text().split()
            if quota != "max":
                cpus = min(cpus, int(quota) // int(period))
    return max(1, min(10, cpus // threads))


def memory_room():
    """GiB available after headroom for the host and the training process."""
    room = float("inf")
    info = Path("/proc/meminfo")
    if info.is_file():
        lines = (line.split(":") for line in info.read_text().splitlines())
        fields = {k: int(v.split()[0]) / 2**20 for k, v in lines}
        room = fields["MemAvailable"] - min(8, 0.15 * fields["MemTotal"])
    for group in cgroups():
        limit = group / "memory.max"
        if limit.is_file() and (value := limit.read_text().strip()) != "max":
            cap = int(value) / GIB
            used = int((group / "memory.current").read_text()) / GIB
            room = min(room, cap - used - min(8, 0.15 * cap))
    return room


def route_memory(design):
    """Approximate peak GiB for a post-GRT call, including the timing report."""
    # Larger designs need space for routing data in addition to the loaded ODB.
    mib = (design / "floorplan.odb").stat().st_size / 2**20
    return max(PEAK_GIB.get(design.name, 1.25), 0.75 + math.ceil(mib / 10) / 4)


class RoutingPool(ThreadPoolExecutor):
    """Reserve peak memory before launch. Futures keep the original submission order."""

    def __init__(self, workers, threads):
        slots = cpu_slots(threads)
        super().__init__(max_workers=slots if workers == "auto" else min(workers, slots))
        self.ready = Condition()
        self.reserved = 0.0

    def submit(self, evaluator, centers, folder):
        if not hasattr(evaluator, "design"):
            return super().submit(evaluator, centers, folder)
        return super().submit(self._route, evaluator, centers, folder)

    def _route(self, evaluator, centers, folder):
        peak = route_memory(evaluator.design)
        with self.ready:
            while True:
                volume = shutil.disk_usage(next(p for p in folder.parents if p.exists()))
                if volume.free < min(12 * GIB, volume.total * 0.05):
                    raise RuntimeError(f"Insufficient space for routing under {folder}")
                if peak + self.reserved <= memory_room():
                    self.reserved += peak
                    break
                if not self.reserved:
                    raise RuntimeError(f"Insufficient memory to route {evaluator.design.name}")
                self.ready.wait()
        try:
            return evaluator(centers, folder)
        finally:
            with self.ready:
                self.reserved -= peak
                self.ready.notify_all()
