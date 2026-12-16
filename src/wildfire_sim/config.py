"""Simulation configuration and basic numerical safety checks."""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SimulationConfig:
    grid_size: int = 128
    steps: int = 100
    agent_count: int = 8
    seed: int = 42
    time_step: float = 1.0
    diffusivity: float = 0.12
    wind_x: float = 0.2
    wind_y: float = 0.0
    ignition_temperature: float = 1.0
    heat_release: float = 0.8
    cooling_rate: float = 0.08
    fuel_burn_rate: float = 0.025
    spread_rate: float = 0.16
    suppression_radius: int = 2
    video_fps: int = 30

    def __post_init__(self) -> None:
        if self.grid_size < 8:
            raise ValueError("grid_size must be at least 8")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.agent_count < 0:
            raise ValueError("agent_count cannot be negative")
        if self.time_step <= 0:
            raise ValueError("time_step must be positive")
        if self.diffusivity < 0 or self.diffusivity * self.time_step > 0.24:
            raise ValueError("diffusivity * time_step must be between 0 and 0.24")
        if max(abs(self.wind_x), abs(self.wind_y)) * self.time_step > 1:
            raise ValueError("wind displacement per time step must not exceed one cell")
        if self.suppression_radius < 0:
            raise ValueError("suppression_radius cannot be negative")
        if self.video_fps < 1:
            raise ValueError("video_fps must be positive")

    def as_dict(self) -> dict[str, int | float]:
        """Return JSON-serializable configuration values."""
        return asdict(self)
