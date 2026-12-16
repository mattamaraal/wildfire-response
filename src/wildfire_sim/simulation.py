"""Grid-based wildfire and simple autonomous containment simulation."""

from dataclasses import dataclass
from uuid import uuid4

import numpy as np
from scipy.ndimage import convolve

from wildfire_sim.config import SimulationConfig

_NEIGHBORS = np.array(
    [[0.05, 0.1, 0.05], [0.1, 0.0, 0.1], [0.05, 0.1, 0.05]],
    dtype=np.float64,
)
_LAPLACIAN = np.array(
    [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)


@dataclass
class Drone:
    """A containment unit represented by its current grid coordinate."""

    drone_id: int
    row: int
    column: int


@dataclass(frozen=True)
class StepMetrics:
    """Scalar measurements recorded after one simulation step."""

    step: int
    active_cells: int
    mean_temperature: float
    burned_cells: int


class Simulation:
    """Advance a deterministic-seed, stochastic grid simulation."""

    def __init__(self, config: SimulationConfig):
        self.config = config
        self.run_id = str(uuid4())
        self.rng = np.random.default_rng(config.seed)
        size = config.grid_size
        self.elevation = self.rng.random((size, size), dtype=np.float64)
        self.fuel = np.clip(0.9 - self.elevation * 0.25, 0.0, 1.0)
        self.temperature = np.zeros((size, size), dtype=np.float64)
        self.burning = np.zeros((size, size), dtype=bool)
        self.burned = np.zeros((size, size), dtype=bool)
        self.temperature[size // 2, size // 2] = config.ignition_temperature + 1
        self.burning[size // 2, size // 2] = True
        self.step_number = 0
        self.drones = self._make_drones(config.agent_count)

    @property
    def finished(self) -> bool:
        return self.step_number >= self.config.steps

    def _make_drones(self, count: int) -> list[Drone]:
        size = self.config.grid_size
        return [
            Drone(index, (index * 37 + size // 4) % size, (index * 61 + size // 4) % size)
            for index in range(count)
        ]

    def step(self) -> StepMetrics:
        """Advance fire, temperature, and drone state by one time step."""
        if self.finished:
            raise StopIteration("simulation has reached its configured step count")

        config = self.config
        burning = self.burning.copy()
        temperature = self.temperature
        laplacian = convolve(temperature, _LAPLACIAN, mode="nearest")
        gradient_y, gradient_x = np.gradient(temperature)
        advection = -(config.wind_x * gradient_x + config.wind_y * gradient_y)
        temperature = temperature + config.time_step * (
            config.diffusivity * laplacian
            + advection
            + config.heat_release * burning
            - config.cooling_rate * temperature
        )
        self.fuel[burning] = np.maximum(
            0.0, self.fuel[burning] - config.fuel_burn_rate * config.time_step
        )
        self.burned |= burning

        neighbor_heat = convolve(burning.astype(np.float64), _NEIGHBORS, mode="constant")
        terrain_factor = 1.0 - 0.2 * self.elevation
        upwind_x = np.zeros_like(burning, dtype=np.float64)
        upwind_y = np.zeros_like(burning, dtype=np.float64)
        if config.wind_x > 0:
            upwind_x[:, 1:] = burning[:, :-1]
        elif config.wind_x < 0:
            upwind_x[:, :-1] = burning[:, 1:]
        if config.wind_y > 0:
            upwind_y[1:, :] = burning[:-1, :]
        elif config.wind_y < 0:
            upwind_y[:-1, :] = burning[1:, :]
        wind_factor = 1.0 + 0.2 * (
            abs(config.wind_x) * upwind_x + abs(config.wind_y) * upwind_y
        )
        ignition_chance = np.clip(
            config.spread_rate * neighbor_heat * terrain_factor * wind_factor,
            0.0,
            0.95,
        )
        new_ignitions = (
            (self.rng.random(self.fuel.shape) < ignition_chance)
            & (self.fuel > 0)
            & ~burning
        )
        temperature[new_ignitions] = np.maximum(
            temperature[new_ignitions], config.ignition_temperature
        )

        self.burning = (
            (burning & (self.fuel > 0))
            | (new_ignitions & (temperature >= config.ignition_temperature))
        )
        self.temperature = np.maximum(0.0, temperature)
        self._move_drones()
        self._suppress_fire()
        self.step_number += 1

        return StepMetrics(
            step=self.step_number,
            active_cells=int(np.count_nonzero(self.burning)),
            mean_temperature=float(np.mean(self.temperature)),
            burned_cells=int(np.count_nonzero(self.burned)),
        )

    def _move_drones(self) -> None:
        targets = np.argwhere(self.burning)
        if not len(targets):
            return
        for drone in self.drones:
            distances = np.abs(targets - (drone.row, drone.column)).sum(axis=1)
            target_row, target_column = targets[int(np.argmin(distances))]
            drone.row += int(np.sign(target_row - drone.row))
            drone.column += int(np.sign(target_column - drone.column))

    def _suppress_fire(self) -> None:
        radius = self.config.suppression_radius
        size = self.config.grid_size
        for drone in self.drones:
            row_start = max(0, drone.row - radius)
            row_end = min(size, drone.row + radius + 1)
            column_start = max(0, drone.column - radius)
            column_end = min(size, drone.column + radius + 1)
            rows, columns = np.ogrid[row_start:row_end, column_start:column_end]
            disk = (
                (rows - drone.row) ** 2 + (columns - drone.column) ** 2
                <= radius**2
            )
            burning_region = self.burning[row_start:row_end, column_start:column_end]
            temperature_region = self.temperature[
                row_start:row_end, column_start:column_end
            ]
            burning_region[disk] = False
            temperature_region[disk] *= 0.4
