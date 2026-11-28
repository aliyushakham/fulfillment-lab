"""Immutable inputs. All time is seconds; all distance is metres."""

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Layout:
    aisles: int = 8
    bays: int = 12
    aisle_spacing: float = 3.0
    bay_spacing: float = 2.0

    def __post_init__(self):
        if self.aisles < 1 or self.bays < 1 or self.aisle_spacing <= 0 or self.bay_spacing <= 0:
            raise ValueError("Layout dimensions must be positive")

    @property
    def depth(self):
        return (self.bays + 1) * self.bay_spacing

    def location(self, sku):
        if not 0 <= sku < self.aisles * self.bays:
            raise ValueError("SKU outside layout")
        return ((sku // self.bays) * self.aisle_spacing, (sku % self.bays + 1) * self.bay_spacing)


@dataclass(frozen=True)
class Order:
    id: int
    arrival: float
    due: float
    skus: Tuple[int, ...]
    handling_noise: float = 1.0  # simulation-only latent variable, NEVER a model input

    @property
    def units(self):
        return len(self.skus)


@dataclass(frozen=True)
class Config:
    seed: int = 42
    orders: int = 240
    horizon: float = 7200.0
    workers: int = 4
    capacity: int = 18
    max_batch: int = 3
    candidate_pool: int = 10
    scenario: str = "normal"

    def __post_init__(self):
        if self.orders < 1 or self.workers < 1 or self.horizon <= 0:
            raise ValueError("Orders, workers and horizon must be positive")
        if self.capacity < 6 or self.max_batch < 1 or self.candidate_pool < 1:
            raise ValueError("Capacity must be >= 6; batch size and pool must be positive")
        if self.max_batch > 4 or self.candidate_pool > 20:
            raise ValueError("Bounded search requires max_batch <= 4 and candidate_pool <= 20")
        if self.scenario not in {"normal", "peak", "shift", "slow"}:
            raise ValueError("Unknown scenario")
