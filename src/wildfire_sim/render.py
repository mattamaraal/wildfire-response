"""Render simulation state to a 1080p MP4 video."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from wildfire_sim.simulation import Simulation


def render_frame(simulation: Simulation, size: tuple[int, int] = (1920, 1080)) -> np.ndarray:
    """Create one BGR frame showing terrain, fire, and drone positions."""
    terrain = (simulation.elevation * 110 + 35).astype(np.uint8)
    frame = cv2.applyColorMap(terrain, cv2.COLORMAP_TURBO)
    fire_strength = np.clip(simulation.temperature * 100, 0, 255).astype(np.uint8)
    fire_layer = np.zeros_like(frame)
    fire_layer[:, :, 2] = fire_strength
    frame = cv2.addWeighted(frame, 0.8, fire_layer, 0.85, 0)
    frame = cv2.resize(frame, size, interpolation=cv2.INTER_NEAREST)

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    width, height = size
    scale_x = width / simulation.config.grid_size
    scale_y = height / simulation.config.grid_size
    for drone in simulation.drones:
        x = int((drone.column + 0.5) * scale_x)
        y = int((drone.row + 0.5) * scale_y)
        radius = max(4, int(min(scale_x, scale_y) * 0.45))
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(40, 220, 255))
        draw.text((x + radius, y), str(drone.drone_id), fill=(255, 255, 255))
    draw.text((16, 16), "WILDFIRE SIMULATION", fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def render_video(simulation: Simulation, path: Path, fps: int) -> None:
    """Run a fresh simulation and stream each rendered frame to an MP4 writer."""
    path.parent.mkdir(parents=True, exist_ok=True)
    size = (1920, 1080)
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        size,
    )
    if not writer.isOpened():
        raise RuntimeError(
            "Could not open MP4 video writer; install FFmpeg or use --no-video"
        )
    try:
        while True:
            writer.write(render_frame(simulation, size))
            if simulation.finished:
                break
            simulation.step()
    finally:
        writer.release()
