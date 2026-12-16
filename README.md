# Wildfire & Emergency Swarm Tactical Simulator

A runnable starter for experimenting with grid-based fire spread and simple
autonomous containment agents. It includes a NumPy/SciPy simulation, SQLite
logging, and optional 1080p MP4 rendering. It is an educational prototype, not
a validated wildfire prediction or emergency-planning tool.

## Quick start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
wildfire-sim --steps 100 --grid-size 128 --agents 8 --output outputs
```

By default, the command writes `outputs/run.sqlite3` and
`outputs/simulation.mp4`. Pass `--no-video` to skip rendering. MP4 encoding
requires an OpenCV build with a working video backend; FFmpeg installed on the
system is recommended.

## What is included

- Explicit 2D thermal diffusion and wind advection on a bounded grid.
- Stochastic, fuel-limited cellular fire spread with terrain-influenced fuel.
- Basic drone agents that approach active fire cells and suppress a local area.
- SQLite run metadata, per-tick summaries, active-cell samples, and agent paths.
- Pillow/OpenCV rendering of elevation, fire intensity, and drone positions.

Grid coordinates are `(row, column)`; wind components are cells per time step.
The numerical model and drone policy are intentionally simple and should be
extended and validated before drawing operational conclusions. The defaults
are sized for quick local runs rather than the stated 1,000x1,000 performance
target.

## Development

```powershell
python -m pytest
```

The simulation can also be used from Python:

```python
from pathlib import Path
from wildfire_sim import Simulation, SimulationConfig
from wildfire_sim.storage import RunDatabase

config = SimulationConfig(grid_size=96, agent_count=4, seed=7)
simulation = Simulation(config)
with RunDatabase(Path("run.sqlite3"), config) as database:
    database.write_run(simulation.run_id)
    while not simulation.finished:
        metrics = simulation.step()
        database.write_step(simulation, metrics)
```
