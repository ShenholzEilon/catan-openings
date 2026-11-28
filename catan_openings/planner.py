"""Background thread that computes the full master draft for the current board and one ahead."""

from __future__ import annotations

import random
import threading
from dataclasses import dataclass, field

from catanatron.game import Game
from catanatron.models.player import Color

from .board import random_valid_board
from .master import PickRecommendation, apply_pick, recommend_pick
from .simulate import Simulator, new_game

PICKS_PER_BOARD = 8


@dataclass
class BoardPlan:
    map_: object
    seat_order: tuple[Color, ...]
    before_games: list[Game] = field(default_factory=list)  # index k-1: state before pick k
    recs: list[PickRecommendation] = field(default_factory=list)
    final_game: Game | None = None
    status: str = "starting"


def seat_color(seat_order, pick: int) -> Color:
    """Snake order: picks 1-4 go seat 1..4, picks 5-8 go seat 4..1."""
    return seat_order[pick - 1] if pick <= 4 else seat_order[PICKS_PER_BOARD - pick]


class Planner(threading.Thread):
    def __init__(self, sim: Simulator, rng: random.Random, *, n_games: int, n_candidates: int):
        super().__init__(daemon=True)
        self.sim = sim
        self.rng = rng
        self.n_games = n_games
        self.n_candidates = n_candidates
        self.cv = threading.Condition()
        self.boards: dict[int, BoardPlan] = {}
        self.ui_index = 0
        self.stopped = False
        self.paused = False
        self._launched = False  # not Thread._started (Event) — that name is reserved

    def ensure_started(self) -> None:
        """Lazy-start so calibration can own the sim pool without a background trainer race."""
        with self.cv:
            if self._launched or self.stopped:
                return
            self._launched = True
        if not self.is_alive():
            self.start()

    def pause(self) -> None:
        """Stop claiming sim workers (calibration / heavy jobs). Mid-pick finishes, then waits."""
        with self.cv:
            self.paused = True

    def resume(self) -> None:
        with self.cv:
            self.paused = False
            self.cv.notify_all()

    def run(self) -> None:
        try:
            self._loop()
        except Exception:
            if not self.stopped:
                raise

    def _loop(self) -> None:
        idx = 0
        while True:
            with self.cv:
                while not self.stopped and (self.paused or idx > self.ui_index + 1):
                    self.cv.wait()
                if self.stopped:
                    return
                idx = max(idx, self.ui_index)
            self._plan_board(idx)
            idx += 1

    def _abandoned(self, idx: int) -> bool:
        with self.cv:
            return self.stopped or idx < self.ui_index

    def _plan_board(self, idx: int) -> None:
        map_ = random_valid_board().map
        game = new_game(map_, seed=self.rng.getrandbits(32))
        plan = BoardPlan(map_=map_, seat_order=game.state.colors)
        plan.before_games.append(game.copy())
        with self.cv:
            self.boards[idx] = plan
            self.cv.notify_all()

        for pick in range(1, PICKS_PER_BOARD + 1):
            if self._abandoned(idx):
                return
            with self.cv:
                while not self.stopped and self.paused:
                    self.cv.wait()
                if self.stopped or self._abandoned(idx):
                    return

            def status(msg: str, pick=pick) -> None:
                plan.status = f"pick {pick}/8 {msg}"

            rec = recommend_pick(
                game,
                self.sim,
                pick_number=pick,
                n_candidates=self.n_candidates,
                n_games=self.n_games,
                rng=self.rng,
                status=status,
            )
            apply_pick(game, rec.settlement, rec.road)
            with self.cv:
                plan.recs.append(rec)
                if pick < PICKS_PER_BOARD:
                    plan.before_games.append(game.copy())
                else:
                    plan.final_game = game.copy()
                self.cv.notify_all()

    def advance_to(self, idx: int) -> None:
        with self.cv:
            self.ui_index = idx
            self.cv.notify_all()

    def stop(self) -> None:
        with self.cv:
            self.stopped = True
            self.cv.notify_all()
