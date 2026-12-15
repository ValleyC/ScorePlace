"""Measurements, reporting units and placement records."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Measurement:
    """Training feedback in ns and µm, with global routing overflow."""

    wns: float
    tns: float
    wirelength: float
    overflow: float
    endpoint_count: int
    ns_per_unit: float
    paths: tuple[int, ...] = ()

    @property
    def objectives(self):
        return np.array([-self.wns, -self.tns, self.wirelength, self.overflow], dtype=float)


@dataclass
class PostRoute:
    """Setup timing in ns and detailed wire length in µm for a routed design."""

    wns: float
    tns: float
    wirelength: float
    demand: int
    capacity: int

    @property
    def congestion(self):
        return self.demand / self.capacity

    @property
    def objectives(self):
        return np.array([-self.wns, -self.tns, self.wirelength, self.congestion])

    def metrics(self, benchmark):
        return {
            "wns": self.wns,
            "tns": self.tns / 1000 if benchmark == "iccad2015" else self.tns,
            "rwl": self.wirelength / 1e6,
            "congestion": self.congestion,
        }


@dataclass
class Record:
    centers: np.ndarray
    features: np.ndarray
    measurement: Measurement | PostRoute | None
    attempt: int
    call: int = 0
    base: np.ndarray | None = None
