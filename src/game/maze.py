"""Random perfect-maze generation with iterative DFS (recursive backtracking).

A "perfect" maze has exactly one path between any two cells, so the exit is
always reachable from the start.
"""
from __future__ import annotations

import random
from collections import deque

# action -> (d_row, d_col)
DIRECTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


class Maze:
    def __init__(self, rows: int, cols: int, seed: int | None = None):
        self.rows = rows
        self.cols = cols
        self.seed = seed
        # open_dirs[r][c] = set of directions without a wall
        self.open_dirs = [[set() for _ in range(cols)] for _ in range(rows)]
        self.start = (0, 0)
        self.exit = (rows - 1, cols - 1)
        self._carve(random.Random(seed))

    def _carve(self, rng: random.Random) -> None:
        visited = {self.start}
        stack = [self.start]
        while stack:
            r, c = stack[-1]
            candidates = []
            for d, (dr, dc) in DIRECTIONS.items():
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.rows and 0 <= nc < self.cols and (nr, nc) not in visited:
                    candidates.append((d, (nr, nc)))
            if not candidates:
                stack.pop()
                continue
            d, nxt = rng.choice(candidates)
            self.open_dirs[r][c].add(d)
            self.open_dirs[nxt[0]][nxt[1]].add(OPPOSITE[d])
            visited.add(nxt)
            stack.append(nxt)

    def can_move(self, cell: tuple[int, int], direction: str) -> bool:
        return direction in self.open_dirs[cell[0]][cell[1]]

    def neighbor(self, cell: tuple[int, int], direction: str) -> tuple[int, int]:
        dr, dc = DIRECTIONS[direction]
        return cell[0] + dr, cell[1] + dc

    def openings(self, cell: tuple[int, int]) -> set[str]:
        return set(self.open_dirs[cell[0]][cell[1]])

    def shortest_path(self, src=None, dst=None) -> list[tuple[int, int]]:
        """BFS shortest path (list of cells, src and dst included)."""
        src = src or self.start
        dst = dst or self.exit
        parent = {src: None}
        queue = deque([src])
        while queue:
            cell = queue.popleft()
            if cell == dst:
                break
            for d in self.open_dirs[cell[0]][cell[1]]:
                nxt = self.neighbor(cell, d)
                if nxt not in parent:
                    parent[nxt] = cell
                    queue.append(nxt)
        if dst not in parent:
            return []
        path, cell = [], dst
        while cell is not None:
            path.append(cell)
            cell = parent[cell]
        return path[::-1]
