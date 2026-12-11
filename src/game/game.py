"""Pygame front-end of the voice-controlled maze.

Keys:
    Arrow keys      : move one cell (keyboard mode)
    W/A/S/D, X      : simulate a voice command (yukari/sol/asagi/sag/dur)
    Space           : stop
    1 / 2 / 3       : new maze at easy / medium / hard
    R               : new maze at the same level
    Esc             : quit
"""
from __future__ import annotations

import math
import random
import time
from collections import deque
from datetime import datetime

import pygame

from .commands import SILENCE, UNKNOWN, display_name, label_to_action, normalize_label
from .maze import DIRECTIONS, Maze
from .results_log import append_result
from .state import STEP_INTERVAL, GameState

DIFFICULTIES = {1: ("Kolay", 5, 5), 2: ("Orta", 8, 8), 3: ("Zor", 12, 12)}

MAZE_PX = 640
PANEL_W = 340
MARGIN = 20
WIN_W = MAZE_PX + PANEL_W + 3 * MARGIN
WIN_H = MAZE_PX + 2 * MARGIN
FPS = 60

BG = (24, 27, 35)
PANEL_BG = (34, 38, 50)
WALL = (225, 228, 235)
PLAYER = (255, 160, 40)
PLAYER_HIT = (235, 60, 60)
EXIT = (60, 190, 110)
TEXT = (230, 232, 240)
MUTED = (140, 146, 165)
GOOD = (70, 210, 120)
MID = (240, 200, 60)
BAD = (235, 80, 80)

WALL_FLASH_SEC = 0.8     # player blinks red after a wall hit
WALL_TEXT_SEC = 0.75     # total time "DUVAR!" stays on screen
WALL_TEXT_GROW = 0.28    # grow + move + colour phase
WALL_TEXT_FADE = 0.2     # fade-out at the end

# animation / effects
GHOST_INTERVAL = 0.022  # seconds between trail squares while moving
GHOST_LIFE = 0.32       # trail squares fade out after this many seconds
SHAKE_SEC = 0.3
SHAKE_PX = 7
BUMP_SEC = 0.18         # player nudges into the wall and springs back
PARTICLE_COUNT = 16
PARTICLE_COLORS = [(255, 160, 40), (255, 205, 120), (235, 60, 60), (225, 228, 235)]
SIM_KEYS = {
    pygame.K_w: "yukari",
    pygame.K_s: "asagi",
    pygame.K_a: "sol",
    pygame.K_d: "sag",
    pygame.K_x: "dur",
}
ARROW_KEYS = {
    pygame.K_UP: "up",
    pygame.K_DOWN: "down",
    pygame.K_LEFT: "left",
    pygame.K_RIGHT: "right",
}


def confidence_color(conf: float | None, threshold: float) -> tuple[int, int, int]:
    if conf is None:
        return TEXT
    if conf >= max(threshold, 0.85):
        return GOOD
    if conf >= threshold:
        return MID
    return BAD


class MazeGame:
    def __init__(
        self,
        listener,
        difficulty: int = 2,
        seed: int | None = None,
        player: str = "anonim",
        mode: str = "ses",
        threshold: float = 0.7,
        log_path: str = "results/user_test.csv",
        class_thresholds: dict[str, float] | None = None,
        stop_at_junctions: bool = True,
    ):
        pygame.init()
        pygame.display.set_caption("Sesli Labirent")
        self.window = pygame.display.set_mode((WIN_W, WIN_H))
        # everything is drawn on this canvas, which is blitted with a shake offset
        self.screen = pygame.Surface((WIN_W, WIN_H))
        self.rng = random.Random()
        self._dt = 1.0 / FPS
        self.clock = pygame.time.Clock()
        self.listener = listener
        self.player = player
        self.mode = mode
        self.threshold = threshold
        self.class_thresholds = dict(class_thresholds or {})
        self.log_path = log_path
        self.stop_at_junctions = stop_at_junctions
        self.fixed_seed = seed
        self.font_big = self._font(54, bold=True)
        self.font_mid = self._font(28, bold=True)
        self.font = self._font(22)
        self.font_small = self._font(17)
        self.font_wall = self._font(84, bold=True)
        self.font_cmd = self._font(40, bold=True)   # heard command name (fixed size)
        self.font_pct = self._font(30, bold=True)   # heard command confidence (fixed size)
        self.history: list[tuple[str, float | None, bool]] = []
        self.heard: tuple[str, float | None, bool] | None = None
        self._last_pred_seen = None
        self.running = True
        self.new_game(difficulty)

    @staticmethod
    def _font(size: int, bold: bool = False) -> pygame.font.Font:
        return pygame.font.SysFont("arial,helvetica,dejavusans,freesans", size, bold=bold)

    # ------------------------------------------------------------------ setup
    def new_game(self, difficulty: int, keep_seed: bool = True) -> None:
        self.difficulty = difficulty
        name, rows, cols = DIFFICULTIES[difficulty]
        seed = self.fixed_seed if (keep_seed and self.fixed_seed is not None) else int(time.time() * 1000) % 1_000_000
        self.maze = Maze(rows, cols, seed=seed)
        self.state = GameState(self.maze, stop_at_junctions=self.stop_at_junctions)
        self.optimal_steps = len(self.maze.shortest_path()) - 1
        self.cell = MAZE_PX // max(rows, cols)
        self.offset = (MARGIN + (MAZE_PX - self.cell * cols) // 2, MARGIN + (MAZE_PX - self.cell * rows) // 2)
        self.logged = False
        # animation state
        self.render_pos = [float(self.maze.start[0]), float(self.maze.start[1])]  # (row, col) in cells
        self.waypoints: deque[tuple[int, int]] = deque()
        self._trail_seen = len(self.state.trail)
        self.ghosts: list[tuple[float, float, float]] = []  # (row, col, born)
        self._last_ghost = 0.0
        self.particles: list[dict] = []
        self._seen_hit_time = self.state.last_wall_hit_time
        self.hit_time = float("-inf")
        self.hit_dir: str | None = None

    # ------------------------------------------------------------------ input
    def handle_voice_label(self, label: str, confidence: float | None) -> None:
        canonical = normalize_label(label)
        action = label_to_action(canonical)
        accepted = action is not None
        self.heard = (canonical, confidence, accepted)
        self.history.insert(0, self.heard)
        del self.history[8:]
        if accepted:
            self.state.apply_action(action, time.monotonic(), slide=True)

    def _poll_listener(self) -> None:
        command = self.listener.get_command()
        pred = getattr(self.listener, "last_prediction", None)
        if command is not None:
            same = pred is not None and normalize_label(pred[0]) == normalize_label(command)
            self.handle_voice_label(command, pred[1] if same else None)
            self._last_pred_seen = pred
        elif pred is not None and pred is not self._last_pred_seen:
            # a prediction the listener rejected (low confidence, unknown word...)
            self._last_pred_seen = pred
            canonical = normalize_label(pred[0])
            if canonical != SILENCE:
                self.heard = (canonical, pred[1], False)

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key in (pygame.K_1, pygame.K_2, pygame.K_3):
                    self.new_game(event.key - pygame.K_0)
                elif event.key == pygame.K_r:
                    self.new_game(self.difficulty, keep_seed=False)
                elif event.key in ARROW_KEYS:
                    self.state.apply_action(ARROW_KEYS[event.key], time.monotonic(), slide=False)
                elif event.key == pygame.K_SPACE:
                    self.state.apply_action("stop", time.monotonic(), slide=False)
                elif event.key in SIM_KEYS:
                    self.handle_voice_label(SIM_KEYS[event.key], 1.0)

    # ------------------------------------------------------------------ loop
    def step(self) -> None:
        """One frame: input, logic, drawing."""
        self._handle_events()
        self._poll_listener()
        now = time.monotonic()
        self.state.update(now)
        self._update_effects(now, self._dt)
        if self.state.won and not self.logged:
            self._log_result(now)
        self._draw(now)
        self.window.fill(BG)
        self.window.blit(self.screen, self._shake_offset(now))
        pygame.display.flip()
        self._dt = min(self.clock.tick(FPS) / 1000.0, 0.1)

    # ------------------------------------------------------------------ effects
    def _update_effects(self, now: float, dt: float) -> None:
        # 1) follow the logical path cell by cell (never cuts corners through walls)
        if len(self.state.trail) > self._trail_seen:
            self.waypoints.extend(self.state.trail[self._trail_seen:])
            self._trail_seen = len(self.state.trail)
        speed = (1.0 / STEP_INTERVAL) * (1.0 + 0.6 * max(0, len(self.waypoints) - 1))  # cells/s, catches up
        remaining = speed * dt
        moving = bool(self.waypoints)
        while remaining > 0 and self.waypoints:
            tr, tc = self.waypoints[0]
            dr, dc = tr - self.render_pos[0], tc - self.render_pos[1]
            dist = math.hypot(dr, dc)
            if dist <= remaining:
                self.render_pos = [float(tr), float(tc)]
                self.waypoints.popleft()
                remaining -= dist
            else:
                self.render_pos[0] += dr / dist * remaining
                self.render_pos[1] += dc / dist * remaining
                remaining = 0

        # 2) fading trail squares behind the moving object
        if moving and now - self._last_ghost >= GHOST_INTERVAL:
            self.ghosts.append((self.render_pos[0], self.render_pos[1], now))
            self._last_ghost = now
        self.ghosts = [g for g in self.ghosts if now - g[2] < GHOST_LIFE]

        # 3) wall hit -> shake, bump, particles
        if self.state.last_wall_hit_time != self._seen_hit_time:
            self._seen_hit_time = self.state.last_wall_hit_time
            self.hit_time = now
            self.hit_dir = self.state.last_wall_hit_dir
            self._spawn_particles()
        for p in self.particles:
            p["x"] += p["vx"] * dt
            p["y"] += p["vy"] * dt
            drag = math.exp(-5.0 * dt)
            p["vx"] *= drag
            p["vy"] *= drag
            p["age"] += dt
        self.particles = [p for p in self.particles if p["age"] < p["life"]]

    def _spawn_particles(self) -> None:
        cx, cy = self._render_center()
        dr, dc = DIRECTIONS.get(self.hit_dir, (0, 0))
        # contact point on the wall side; particles bounce back from the wall
        px, py = cx + dc * self.cell * 0.48, cy + dr * self.cell * 0.48
        base = math.atan2(-dr, -dc) if (dr or dc) else 0.0
        spread = math.radians(80) if (dr or dc) else math.pi
        for _ in range(PARTICLE_COUNT):
            ang = base + self.rng.uniform(-spread, spread)
            spd = self.rng.uniform(60, 200) * max(0.6, self.cell / 64)
            self.particles.append({
                "x": px, "y": py,
                "vx": math.cos(ang) * spd, "vy": math.sin(ang) * spd,
                "age": 0.0, "life": self.rng.uniform(0.3, 0.55),
                "size": self.rng.uniform(1.5, 3.5) * max(0.7, self.cell / 64),
                "color": self.rng.choice(PARTICLE_COLORS),
            })

    def _shake_offset(self, now: float) -> tuple[int, int]:
        age = now - self.hit_time
        if age >= SHAKE_SEC:
            return 0, 0
        amp = SHAKE_PX * (1 - age / SHAKE_SEC)
        return round(self.rng.uniform(-amp, amp)), round(self.rng.uniform(-amp, amp))

    def _render_center(self) -> tuple[float, float]:
        r, c = self.render_pos
        return self.offset[0] + (c + 0.5) * self.cell, self.offset[1] + (r + 0.5) * self.cell

    def run(self) -> None:
        while self.running:
            self.step()
        pygame.quit()

    def _log_result(self, now: float) -> None:
        self.logged = True
        name, rows, cols = DIFFICULTIES[self.difficulty]
        append_result(
            self.log_path,
            {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "player": self.player,
                "mode": self.mode,
                "difficulty": name,
                "size": f"{rows}x{cols}",
                "seed": self.maze.seed,
                "time_sec": round(self.state.elapsed(now), 2),
                "steps": self.state.steps,
                "optimal_steps": self.optimal_steps,
                "wall_hits": self.state.wall_hits,
                "commands": self.state.commands,
            },
        )

    # ------------------------------------------------------------------ draw
    def _cell_rect(self, r: int, c: int) -> pygame.Rect:
        return pygame.Rect(self.offset[0] + c * self.cell, self.offset[1] + r * self.cell, self.cell, self.cell)

    def _draw(self, now: float) -> None:
        self.screen.fill(BG)
        self._draw_maze(now)
        self._draw_panel(now)
        self._draw_wall_text(now)
        if self.state.won:
            self._draw_win(now)

    def _draw_maze(self, now: float) -> None:
        cell = self.cell
        wall_w = max(2, cell // 14)
        er, ec = self.maze.exit
        pygame.draw.rect(self.screen, EXIT, self._cell_rect(er, ec).inflate(-wall_w * 2, -wall_w * 2), border_radius=6)
        self._draw_ghosts(now)
        for r in range(self.maze.rows):
            for c in range(self.maze.cols):
                rect = self._cell_rect(r, c)
                opened = self.maze.open_dirs[r][c]
                if "up" not in opened:
                    pygame.draw.line(self.screen, WALL, rect.topleft, rect.topright, wall_w)
                if "left" not in opened:
                    pygame.draw.line(self.screen, WALL, rect.topleft, rect.bottomleft, wall_w)
                if r == self.maze.rows - 1 and "down" not in opened:
                    pygame.draw.line(self.screen, WALL, rect.bottomleft, rect.bottomright, wall_w)
                if c == self.maze.cols - 1 and "right" not in opened:
                    pygame.draw.line(self.screen, WALL, rect.topright, rect.bottomright, wall_w)
        hit = now - self.state.last_wall_hit_time < WALL_FLASH_SEC
        cx, cy = self._render_center()
        age = now - self.hit_time
        if age < BUMP_SEC and self.hit_dir in DIRECTIONS:
            dr, dc = DIRECTIONS[self.hit_dir]
            push = math.sin(math.pi * age / BUMP_SEC) * cell * 0.14
            cx, cy = cx + dc * push, cy + dr * push
        pygame.draw.circle(self.screen, PLAYER_HIT if hit else PLAYER, (round(cx), round(cy)), int(cell * 0.32))
        self._draw_particles()

    def _draw_ghosts(self, now: float) -> None:
        for r, c, born in self.ghosts:
            k = 1.0 - (now - born) / GHOST_LIFE  # 1 -> 0
            size = max(2, int(self.cell * (0.22 + 0.26 * k)))
            surf = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.rect(surf, (*PLAYER, int(150 * k * k)), surf.get_rect(), border_radius=max(1, size // 5))
            x = self.offset[0] + (c + 0.5) * self.cell - size / 2
            y = self.offset[1] + (r + 0.5) * self.cell - size / 2
            self.screen.blit(surf, (round(x), round(y)))

    def _draw_particles(self) -> None:
        for p in self.particles:
            k = 1.0 - p["age"] / p["life"]
            size = max(1, round(p["size"] * (0.5 + 0.5 * k)) * 2)
            surf = pygame.Surface((size, size), pygame.SRCALPHA)
            pygame.draw.rect(surf, (*p["color"], int(255 * k)), surf.get_rect())
            self.screen.blit(surf, (round(p["x"] - size / 2), round(p["y"] - size / 2)))

    def _text(self, text, font, color, pos, anchor="topleft") -> pygame.Rect:
        surf = font.render(text, True, color)
        rect = surf.get_rect(**{anchor: pos})
        self.screen.blit(surf, rect)
        return rect

    def _threshold_for(self, label: str | None) -> float:
        """Threshold of this command (per-command override, else the global one)."""
        return self.class_thresholds.get(label, self.threshold) if label else self.threshold

    def _draw_panel(self, now: float) -> None:
        x0 = MAZE_PX + 2 * MARGIN
        panel = pygame.Rect(x0, MARGIN, PANEL_W, MAZE_PX)
        pygame.draw.rect(self.screen, PANEL_BG, panel, border_radius=12)
        x = x0 + 18
        y = MARGIN + 16
        self._text("SESLİ LABİRENT", self.font_mid, TEXT, (x, y))
        name, rows, cols = DIFFICULTIES[self.difficulty]
        y += 40
        self._text(f"Seviye: {name} ({rows}×{cols})", self.font, MUTED, (x, y))

        # --- heard command indicator: label left, confidence right, fixed font sizes
        y += 42
        box = pygame.Rect(x - 6, y, PANEL_W - 24, 128)
        pygame.draw.rect(self.screen, BG, box, border_radius=10)
        left, right = box.x + 14, box.right - 14
        self._text("DUYULAN KOMUT", self.font_small, MUTED, (left, y + 12))
        row_y = y + 62
        if self.heard is None:
            self._text("—", self.font_cmd, MUTED, (left, row_y), anchor="midleft")
        else:
            label, conf, accepted = self.heard
            color = confidence_color(conf, self._threshold_for(label)) if accepted else MUTED
            status = "KABUL" if accepted else "YOK SAYILDI"
            self._text(status, self.font_small, color, (right, y + 12), anchor="topright")
            pct = "—" if conf is None else f"%{round(conf * 100)}"
            pct_rect = self._text(pct, self.font_pct, color, (right, row_y), anchor="midright")
            self._text(self._command_text(label, pct_rect.left - left - 12), self.font_cmd, color,
                       (left, row_y), anchor="midleft")
            bar = pygame.Rect(left, y + 98, right - left, 10)
            pygame.draw.rect(self.screen, PANEL_BG, bar, border_radius=5)
            if conf is not None:
                filled = bar.copy()
                filled.width = int(bar.width * max(0.0, min(1.0, conf)))
                pygame.draw.rect(self.screen, color, filled, border_radius=5)
            tx = bar.x + int(bar.width * self._threshold_for(label))
            pygame.draw.line(self.screen, TEXT, (tx, bar.y - 3), (tx, bar.bottom + 3), 2)

        # --- stats
        y += 146
        st = self.state
        for line in (
            f"Süre: {st.elapsed(now):5.1f} sn",
            f"Adım: {st.steps}   (en kısa: {self.optimal_steps})",
            f"Duvara çarpma: {st.wall_hits}",
            f"Oyuncu: {self.player}  |  Mod: {self.mode}",
        ):
            self._text(line, self.font, TEXT, (x, y))
            y += 30

        # --- history
        y += 8
        self._text("Son komutlar", self.font_small, MUTED, (x, y))
        y += 24
        for label, conf, accepted in self.history[:5]:
            color = TEXT if accepted else MUTED
            dot = confidence_color(conf, self._threshold_for(label)) if accepted else MUTED
            pygame.draw.circle(self.screen, dot, (x + 4, y + 10), 4)
            self._text(self._command_text(label, 200), self.font_small, color, (x + 16, y))
            pct = "—" if conf is None else f"%{round(conf * 100)}"
            self._text(pct, self.font_small, color, (box.right - 14, y), anchor="topright")
            y += 22

        help_lines = ["Oklar: adım   Boşluk: dur", "WASD/X: sesli komut simülasyonu", "1/2/3: seviye   R: yeni   Esc: çıkış"]
        hy = MARGIN + MAZE_PX - 16 - 20 * len(help_lines)
        for line in help_lines:
            self._text(line, self.font_small, MUTED, (x, hy))
            hy += 20

    def _command_text(self, label: str, max_width: int) -> str:
        """Upper-case command name; never changes font size, falls back to '?' if too wide."""
        shown = display_name(label)
        return shown if self.font_cmd.size(shown)[0] <= max_width else "?"

    def _draw_wall_text(self, now: float) -> None:
        """"DUVAR!" grows at the centre of the maze area (not the whole window),
        its colour goes from faint to full red, then it fades out quickly."""
        age = now - self.hit_time
        if age >= WALL_TEXT_SEC:
            return
        grow = min(1.0, age / WALL_TEXT_GROW)
        ease = 1 - (1 - grow) ** 3  # ease-out cubic
        overshoot = 1 + 0.12 * math.sin(math.pi * grow)  # small "pop" while growing
        scale = (0.25 + 0.75 * ease) * overshoot
        fade_start = WALL_TEXT_SEC - WALL_TEXT_FADE
        alpha = 1.0 if age < fade_start else 1.0 - (age - fade_start) / WALL_TEXT_FADE
        faint = tuple(int(b + (c - b) * 0.25) for c, b in zip(BAD, BG))  # washed-out red
        color = tuple(int(f + (c - f) * ease) for f, c in zip(faint, BAD))

        x, y = MARGIN + MAZE_PX / 2, MARGIN + MAZE_PX / 2  # centre of the maze area

        text = self.font_wall.render("DUVAR!", True, color)
        shadow = self.font_wall.render("DUVAR!", True, (0, 0, 0))
        w, h = text.get_size()
        canvas = pygame.Surface((w + 6, h + 6), pygame.SRCALPHA)
        shadow.set_alpha(140)
        canvas.blit(shadow, (5, 5))
        canvas.blit(text, (1, 1))
        size = (max(1, int(canvas.get_width() * scale)), max(1, int(canvas.get_height() * scale)))
        canvas = pygame.transform.smoothscale(canvas, size)
        canvas.set_alpha(int(255 * alpha * (0.35 + 0.65 * ease)))
        self.screen.blit(canvas, canvas.get_rect(center=(round(x), round(y))))

    def _draw_win(self, now: float) -> None:
        overlay = pygame.Surface((MAZE_PX, MAZE_PX), pygame.SRCALPHA)
        overlay.fill((10, 12, 18, 215))
        self.screen.blit(overlay, (MARGIN, MARGIN))
        cx, cy = MARGIN + MAZE_PX // 2, MARGIN + MAZE_PX // 2
        self._text("KAZANDIN!", self.font_big, GOOD, (cx, cy - 110), anchor="center")
        st = self.state
        lines = [
            f"Süre: {st.elapsed(now):.1f} sn",
            f"Adım: {st.steps} (en kısa yol: {self.optimal_steps})",
            f"Duvara çarpma: {st.wall_hits}",
            f"Komut sayısı: {st.commands}",
        ]
        for i, line in enumerate(lines):
            self._text(line, self.font, TEXT, (cx, cy - 40 + i * 32), anchor="center")
        self._text("R: yeni labirent   1/2/3: seviye   Esc: çıkış", self.font_small, MUTED, (cx, cy + 110), anchor="center")
