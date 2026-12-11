"""Pure game logic (no pygame), so it can be unit-tested.

Movement rules:
- Keyboard arrow: exactly one cell.
- Voice command: the object keeps sliding in that direction until it hits a
  wall, a junction/bend, the exit, or the player says "dur". One voice command
  per cell would be too slow because speech recognition has ~1 s latency.
"""
from __future__ import annotations

from .maze import OPPOSITE, Maze

STEP_INTERVAL = 0.18  # seconds between cells while sliding


class GameState:
    def __init__(self, maze: Maze, stop_at_junctions: bool = True):
        self.maze = maze
        self.stop_at_junctions = stop_at_junctions
        self.pos = maze.start
        self.moving: str | None = None
        self.steps = 0
        self.wall_hits = 0
        self.commands = 0
        self.start_time: float | None = None
        self.end_time: float | None = None
        self.last_wall_hit_time = float("-inf")
        self.last_wall_hit_dir: str | None = None
        self.trail = [maze.start]
        self._next_step_time = 0.0

    @property
    def won(self) -> bool:
        return self.end_time is not None

    def elapsed(self, now: float) -> float:
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time is not None else now
        return end - self.start_time

    def apply_action(self, action: str, now: float, slide: bool) -> str:
        """Returns one of: 'moved', 'blocked', 'stopped', 'ignored'."""
        if self.won or action is None:
            return "ignored"
        self.commands += 1
        if action == "stop":
            self.moving = None
            return "stopped"
        if self.start_time is None:
            self.start_time = now
        if not self.maze.can_move(self.pos, action):
            self.wall_hits += 1
            self.last_wall_hit_time = now
            self.last_wall_hit_dir = action
            self.moving = None
            return "blocked"
        self._step(action, now)
        if slide and not self.won and self._should_continue(action):
            self.moving = action
            self._next_step_time = now + STEP_INTERVAL
        else:
            self.moving = None
        return "moved"

    def update(self, now: float) -> None:
        if self.moving is None or self.won or now < self._next_step_time:
            return
        direction = self.moving
        if not self.maze.can_move(self.pos, direction):
            self.moving = None
            return
        self._step(direction, now)
        if not self.won and self._should_continue(direction):
            self._next_step_time = now + STEP_INTERVAL
        else:
            self.moving = None

    def _should_continue(self, direction: str) -> bool:
        if not self.maze.can_move(self.pos, direction):
            return False
        if not self.stop_at_junctions:
            return True
        # continue only through straight corridors (forward is the only exit)
        exits = self.maze.openings(self.pos) - {OPPOSITE[direction]}
        return exits == {direction}

    def _step(self, direction: str, now: float) -> None:
        self.pos = self.maze.neighbor(self.pos, direction)
        self.steps += 1
        self.trail.append(self.pos)
        if self.pos == self.maze.exit:
            self.end_time = now
            self.moving = None
