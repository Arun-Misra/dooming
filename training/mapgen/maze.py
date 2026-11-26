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


def generate(size: tuple[int, int], *, complexity: float, density: float, seed: int):
    raise NotImplementedError("phase 1: port MazeExplorer Maze.create_maze")
