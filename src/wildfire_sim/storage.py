"""SQLite persistence for simulation runs and spatial activity."""

import json
import sqlite3
from pathlib import Path

from wildfire_sim.config import SimulationConfig
from wildfire_sim.simulation import Simulation, StepMetrics


class RunDatabase:
    """Store run metadata, per-step metrics, active cells, and drone paths."""

    def __init__(self, path: Path, config: SimulationConfig):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.config = config
        self._create_tables()

    def _create_tables(self) -> None:
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                config_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS steps (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                step INTEGER NOT NULL,
                active_cells INTEGER NOT NULL,
                mean_temperature REAL NOT NULL,
                burned_cells INTEGER NOT NULL,
                PRIMARY KEY (run_id, step)
            );
            CREATE TABLE IF NOT EXISTS active_cells (
                run_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                row INTEGER NOT NULL,
                column INTEGER NOT NULL,
                temperature REAL NOT NULL,
                fuel REAL NOT NULL,
                elevation REAL NOT NULL,
                PRIMARY KEY (run_id, step, row, column),
                FOREIGN KEY (run_id, step) REFERENCES steps(run_id, step)
            );
            CREATE TABLE IF NOT EXISTS drone_positions (
                run_id TEXT NOT NULL,
                step INTEGER NOT NULL,
                drone_id INTEGER NOT NULL,
                row INTEGER NOT NULL,
                column INTEGER NOT NULL,
                PRIMARY KEY (run_id, step, drone_id),
                FOREIGN KEY (run_id, step) REFERENCES steps(run_id, step)
            );
            """
        )
        self.connection.commit()

    def write_run(self, run_id: str) -> None:
        self.connection.execute(
            "INSERT INTO runs (run_id, config_json) VALUES (?, ?)",
            (run_id, json.dumps(self.config.as_dict(), sort_keys=True)),
        )
        self.connection.commit()

    def write_step(self, simulation: Simulation, metrics: StepMetrics) -> None:
        run_id = simulation.run_id
        step = metrics.step
        self.connection.execute(
            "INSERT INTO steps VALUES (?, ?, ?, ?, ?)",
            (
                run_id,
                step,
                metrics.active_cells,
                metrics.mean_temperature,
                metrics.burned_cells,
            ),
        )
        active_rows, active_columns = simulation.burning.nonzero()
        self.connection.executemany(
            "INSERT INTO active_cells VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                (
                    run_id,
                    step,
                    int(row),
                    int(column),
                    float(simulation.temperature[row, column]),
                    float(simulation.fuel[row, column]),
                    float(simulation.elevation[row, column]),
                )
                for row, column in zip(active_rows, active_columns)
            ),
        )
        self.connection.executemany(
            "INSERT INTO drone_positions VALUES (?, ?, ?, ?, ?)",
            (
                (run_id, step, drone.drone_id, drone.row, drone.column)
                for drone in simulation.drones
            ),
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "RunDatabase":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        if exc_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()
        self.close()
