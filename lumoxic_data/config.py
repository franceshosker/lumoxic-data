"""Dataset configuration."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class DataConfig:
    output_dir: str = "datasets"
    seed: int = 42
    threshold: float = 45.0
    max_bounces: int = 16
    wavelength_range: tuple[int, int] = (380, 780)
    angle_range: tuple[float, float] = (5.0, 85.0)
    default_format: str = "json"

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)
