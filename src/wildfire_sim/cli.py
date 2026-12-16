"""Command-line entry point for running a simulation."""

import argparse
from pathlib import Path

from wildfire_sim.config import SimulationConfig
from wildfire_sim.render import render_video
from wildfire_sim.simulation import Simulation
from wildfire_sim.storage import RunDatabase


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a wildfire response simulation.")
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--agents", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--no-video", action="store_true", help="skip MP4 rendering")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = SimulationConfig(
        grid_size=args.grid_size,
        steps=args.steps,
        agent_count=args.agents,
        seed=args.seed,
    )
    database_path = args.output / "run.sqlite3"
    video_path = args.output / "simulation.mp4"

    simulation = Simulation(config)
    with RunDatabase(database_path, config) as database:
        database.write_run(simulation.run_id)
        while not simulation.finished:
            metrics = simulation.step()
            database.write_step(simulation, metrics)

    if not args.no_video:
        render_video(Simulation(config), video_path, config.video_fps)
    print("Simulation complete.")
    print("Database:", database_path)
    if not args.no_video:
        print("Video:", video_path)


if __name__ == "__main__":
    main()
