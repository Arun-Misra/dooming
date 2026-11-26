# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License. See THIRD_PARTY_NOTICES.md.
"""Procedural maze topology, ported from MazeExplorer `mazeexplorer/maze.py`.

Only the generator is ported: MazeExplorer's ViZDoom wrapper, ACS template and
`acc` submodule are intentionally not used (the official wrapper already derives
rays, doors and key flags from engine state).

Phase 1 target API: `generate(size, complexity, density, seed) -> np.ndarray[bool]`,
`True` = wall. The port must keep the upstream algorithm and header intact.
"""

from __future__ import annotations

import numpy as np


def generate(
    size: tuple[int, int],
    *,
    complexity: float = 0.75,
    density: float = 0.75,
    seed: int = 0,
) -> np.ndarray:
    """Generate a boolean maze grid where ``True`` indicates a solid wall.

    Ported from ``Maze.create_maze`` in Microsoft MazeExplorer (MIT License).
    Even dimensions are rounded up to the next odd integer so outer borders and
    interior walls align on alternating grid coordinates.
    """
    rows, cols = size
    if rows < 3 or cols < 3:
        raise ValueError(f"maze size must be at least (3, 3), got {size}")

    shape = ((rows // 2) * 2 + 1, (cols // 2) * 2 + 1)
    n_complexity = int(complexity * (5 * (shape[0] + shape[1])))
    n_density = int(density * ((shape[0] // 2) * (shape[1] // 2)))

    rng = np.random.default_rng(seed)
    grid = np.zeros(shape, dtype=bool)
    grid[0, :] = grid[-1, :] = True
    grid[:, 0] = grid[:, -1] = True

    half_h = shape[0] // 2
    half_w = shape[1] // 2

    for _ in range(n_density):
        x = int(rng.integers(0, half_w + 1)) * 2
        y = int(rng.integers(0, half_h + 1)) * 2
        grid[y, x] = True

        for _ in range(n_complexity):
            neighbours: list[tuple[int, int]] = []
            if x > 1:
                neighbours.append((y, x - 2))
            if x < shape[1] - 2:
                neighbours.append((y, x + 2))
            if y > 1:
                neighbours.append((y - 2, x))
            if y < shape[0] - 2:
                neighbours.append((y + 2, x))

            if not neighbours:
                break

            ny, nx = neighbours[int(rng.integers(0, len(neighbours)))]
            if not grid[ny, nx]:
                grid[ny, nx] = True
                grid[ny + (y - ny) // 2, nx + (x - nx) // 2] = True
                x, y = nx, ny

    return grid
