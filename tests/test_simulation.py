import sqlite3

import numpy as np
import pytest

from wildfire_sim import Simulation, SimulationConfig
from wildfire_sim.storage import RunDatabase


def test_simulation_advances_and_respects_temperature_bounds() -> None:
    simulation = Simulation(SimulationConfig(grid_size=24, steps=3, agent_count=2, seed=1))

    metrics = simulation.step()

    assert metrics.step == 1
    assert metrics.active_cells >= 0
    assert np.isfinite(simulation.temperature).all()
    assert simulation.temperature.min() >= 0
    assert len(simulation.drones) == 2


def test_simulation_stops_at_configured_step_count() -> None:
    simulation = Simulation(SimulationConfig(grid_size=16, steps=1, agent_count=0))
    simulation.step()

    with pytest.raises(StopIteration):
        simulation.step()


def test_suppression_does_not_wrap_across_grid_edges() -> None:
    simulation = Simulation(SimulationConfig(grid_size=16, agent_count=1))
    simulation.drones[0].row = 0
    simulation.drones[0].column = 0
    simulation.burning[0, 0] = True
    simulation.burning[-1, -1] = True

    simulation._suppress_fire()

    assert not simulation.burning[0, 0]
    assert simulation.burning[-1, -1]


def test_database_records_step_and_drone_positions(tmp_path) -> None:
    config = SimulationConfig(grid_size=16, steps=1, agent_count=1, seed=2)
    simulation = Simulation(config)
    database_path = tmp_path / "run.sqlite3"

    with RunDatabase(database_path, config) as database:
        database.write_run(simulation.run_id)
        database.write_step(simulation, simulation.step())

    with sqlite3.connect(database_path) as connection:
        step_count = connection.execute("SELECT COUNT(*) FROM steps").fetchone()[0]
        drone_count = connection.execute("SELECT COUNT(*) FROM drone_positions").fetchone()[0]
    assert step_count == 1
    assert drone_count == 1


def test_config_rejects_unstable_diffusion() -> None:
    with pytest.raises(ValueError, match="diffusivity"):
        SimulationConfig(diffusivity=0.3)
