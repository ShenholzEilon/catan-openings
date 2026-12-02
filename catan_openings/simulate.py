"""Monte Carlo playouts with catanatron's ValueFunctionPlayer bots in every seat."""

from __future__ import annotations

import math
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Callable, Hashable

from catanatron.game import TURNS_LIMIT, Game
from catanatron.models.enums import CITY, SETTLEMENT, ActionType
from catanatron.models.player import Color
from catanatron.players.value import get_value_fn
from catanatron.state_functions import player_key

from .v89 import V89HumanTradePlayer, V89PortBuildPlayer

COLORS = (Color.RED, Color.BLUE, Color.WHITE, Color.ORANGE)
CHUNK_SIZE = 4
SETUP_EPSILON = 0.3  # how often an opponent's setup placement is its 2nd/3rd choice instead of its 1st
# Orange: PortBuild (expand/city mods). Others: v89w + human trading only.
PLAYER_CLS = V89PortBuildPlayer
OPPONENT_CLS = V89HumanTradePlayer


def player_for_color(color: Color):
    """Default seating: Orange runs PLAYER_CLS, the rest OPPONENT_CLS (see ``assign_tested_seat``)."""
    if color == Color.ORANGE:
        return PLAYER_CLS(color)
    return OPPONENT_CLS(color)


def assign_tested_seat(game: Game, color: Color) -> None:
    """The seat being evaluated runs PLAYER_CLS; every other seat runs OPPONENT_CLS."""
    game.state.players = [
        PLAYER_CLS(p.color) if p.color == color else OPPONENT_CLS(p.color)
        for p in game.state.players
    ]

Progress = Callable[[int, int], None]


# Cap process-pool size: each worker loads v89w (~hundreds of MB). uncapped
# (cpu_count-2) on a 12-thread box + a second "quick" pool was enough to OOM
# Cursor when sessions were force-killed and orphans piled up.
DEFAULT_MAX_WORKERS = 4
_KEEPER_CMDS = ("trainer.py", "trust_bots.py", "bot_audit.py", "strategy_review.py")


def default_sim_workers() -> int:
    """Safe default worker count (env ``CATAN_SIM_WORKERS`` overrides, hard-capped)."""
    env = os.environ.get("CATAN_SIM_WORKERS")
    if env:
        try:
            return max(1, min(int(env), 8))
        except ValueError:
            pass
    cpus = os.cpu_count() or 2
    return max(1, min(DEFAULT_MAX_WORKERS, cpus - 1))


def _pid_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes

    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if handle:
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    return False


def _kill_pid(pid: int) -> bool:
    import subprocess

    try:
        subprocess.check_call(
            ["taskkill", "/F", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


def reap_orphan_pool_workers(*, aggressive: bool = True) -> int:
    """Kill leftover ProcessPool spawn workers that would otherwise exhaust RAM.

    Force-killing trainer.py / Cursor OOM leaves ``multiprocessing.spawn`` children
    alive. Each holds a full v89w model. By default (``aggressive=True``) we also
    kill spawn workers whose parent is alive but is *not* a known sim entrypoint
    (hung shells used to keep orphans un-reapable).
    """
    if os.name != "nt":
        return 0
    try:
        import json
        import subprocess

        ps = (
            "$all = Get-CimInstance Win32_Process -Filter \"Name = 'python.exe'\"; "
            "$keepers = @($all | Where-Object { $_.CommandLine -and ("
            + " -or ".join(f"$_.CommandLine -match '{k}'" for k in _KEEPER_CMDS)
            + ") } | Select-Object -ExpandProperty ProcessId); "
            "$spawns = @($all | Where-Object { $_.CommandLine -match 'multiprocessing.spawn' } | "
            "Select-Object ProcessId, ParentProcessId); "
            "@{ keepers = @($keepers); spawns = @($spawns) } | ConvertTo-Json -Compress -Depth 4"
        )
        raw = subprocess.check_output(
            ["powershell", "-NoProfile", "-Command", ps],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=45,
        ).strip()
        if not raw:
            return 0
        payload = json.loads(raw)
        keepers = {int(p) for p in (payload.get("keepers") or []) if p is not None}
        rows = payload.get("spawns") or []
        if isinstance(rows, dict):
            rows = [rows]

        killed = 0
        for r in rows:
            pid = int(r["ProcessId"])
            parent = int(r["ParentProcessId"])
            parent_ok = _pid_alive(parent) and (parent in keepers or not aggressive)
            if parent_ok:
                continue
            if _kill_pid(pid):
                killed += 1
        return killed
    except Exception:
        return 0


def new_game(map_, seed: int | None = None) -> Game:
    # Load v89w + spent_offers patches before State is constructed (needed in workers too).
    from .v89 import _install

    _install()
    players = [player_for_color(c) for c in COLORS]
    return Game(players, seed=seed, catan_map=map_)


@dataclass(frozen=True)
class GameDetail:
    winner: str | None  # color value
    setup: dict[str, tuple[int, ...]]  # color value -> settlements at the end of the setup
    road: tuple[int, int] | None  # the evaluated player's road right after this settlement
    expansion: int | None  # the evaluated player's first settlement built after the setup
    # Compact finish for the evaluated seat (for strategy review — not full logs).
    cities: int = 0
    settlements: int = 0
    longest_road: int = 0
    largest_army: int = 0
    vp_cards: int = 0


def game_strength(won: bool, vp: int) -> float:
    """One number per game: half the win, half the victory points (out of 10)."""
    return 0.5 * won + 0.05 * min(vp, 10)


@dataclass
class PlayoutStats:
    wins: int = 0
    vp_total: int = 0
    games: int = 0
    per_seed: dict[int, float] = field(default_factory=dict)  # dice seed -> game_strength
    details: dict[int, GameDetail] = field(default_factory=dict)  # dice seed -> what happened

    @property
    def win_rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def avg_vp(self) -> float:
        return self.vp_total / self.games if self.games else 0.0

    @property
    def margin(self) -> float:
        """95% confidence half-width of the win rate."""
        if not self.games:
            return 0.0
        p = self.win_rate
        return 1.96 * math.sqrt(max(p * (1 - p), 0.01) / self.games)

    @property
    def strength(self) -> float:
        return sum(self.per_seed.values()) / len(self.per_seed) if self.per_seed else 0.0

    def sort_key(self) -> tuple[float, float]:
        return (self.strength, self.win_rate)

    def gap_to(self, other: PlayoutStats) -> tuple[float, float]:
        """Paired comparison on the dice both were played with: (mean strength gap, 95% half-width)."""
        common = [s for s in self.per_seed if s in other.per_seed]
        if len(common) < 2:
            return 0.0, 1.0
        diffs = [self.per_seed[s] - other.per_seed[s] for s in common]
        mean = sum(diffs) / len(diffs)
        var = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
        return mean, max(1.96 * math.sqrt(var / len(diffs)), 0.02)

    def tied_with(self, other: PlayoutStats) -> bool:
        gap, half_width = self.gap_to(other)
        return abs(gap) <= half_width

    def close_to(self, other: PlayoutStats) -> bool:
        """Tied on the score, and the win rates themselves are within 8 points.

        The score's confidence interval can call 28% and 39% a tie. That is too wide to tell a learner
        the two picks are equal.
        """
        return self.tied_with(other) and abs(self.win_rate - other.win_rate) <= 0.08

    def merge(self, other: PlayoutStats) -> None:
        self.wins += other.wins
        self.vp_total += other.vp_total
        self.games += other.games
        self.per_seed.update(other.per_seed)
        self.details.update(other.details)

    def copy(self) -> PlayoutStats:
        return PlayoutStats(
            self.wins,
            self.vp_total,
            self.games,
            dict(self.per_seed),
            dict(self.details),
        )

    def to_checkpoint(self) -> dict:
        """Compact JSON for mid-run resume (omits bulky GameDetail payloads)."""
        return {
            "wins": self.wins,
            "vp_total": self.vp_total,
            "games": self.games,
            "per_seed": {str(k): v for k, v in self.per_seed.items()},
        }

    @classmethod
    def from_checkpoint(cls, raw: dict | None) -> PlayoutStats:
        if not raw:
            return cls()
        per_seed = {int(k): float(v) for k, v in (raw.get("per_seed") or {}).items()}
        return cls(
            wins=int(raw.get("wins", 0) or 0),
            vp_total=int(raw.get("vp_total", 0) or 0),
            games=int(raw.get("games", 0) or 0),
            per_seed=per_seed,
            details={},
        )


def noisy_setup_choice(g: Game, rng: random.Random, epsilon: float):
    """The bot's own choice, except that with probability `epsilon` a settlement placement is
    one of its top 3 instead: opponents that are good but not perfectly predictable."""
    actions = g.playable_actions
    player = g.state.current_player()
    settles = [a for a in actions if a.action_type == ActionType.BUILD_SETTLEMENT]
    if not settles or rng.random() >= epsilon:
        return player.decide(g, actions)
    value_fn = get_value_fn("base_fn", None)
    scores = []
    for a in settles:
        copy = g.copy()
        copy.execute(a)
        scores.append((value_fn(copy, player.color), a))
    top = [a for _score, a in sorted(scores, key=lambda s: -s[0])[:3]]
    return rng.choice(top)


def _finish_setup(g: Game, color: Color, seed: int) -> tuple[dict[str, tuple[int, ...]], tuple[int, int] | None]:
    """Opponents' remaining setup placements are varied per seed; `color` plays its bot's choice.
    Returns everyone's settlements and `color`'s first road."""
    setup_rng = random.Random(seed ^ 0x5E7)
    road = None
    while g.state.is_initial_build_phase and g.winning_color() is None:
        if g.state.current_color() == color:
            action = g.state.current_player().decide(g, g.playable_actions)
            if road is None and action.action_type == ActionType.BUILD_ROAD:
                road = tuple(sorted(action.value))
            g.execute(action)
        else:
            g.execute(noisy_setup_choice(g, setup_rng, SETUP_EPSILON))
    out: dict[str, list[int]] = {}
    for node, (c, _kind) in g.state.board.buildings.items():
        out.setdefault(c.value, []).append(node)
    return {c: tuple(sorted(ns)) for c, ns in out.items()}, road


def _play_out(g: Game, color: Color, setup_nodes: set[int]) -> int | None:
    """Play to the end (like Game.play); returns `color`'s first settlement built after the setup."""
    expansion = None
    while g.winning_color() is None and g.state.num_turns < TURNS_LIMIT:
        g.play_tick()
        if expansion is None:
            new = set(g.state.buildings_by_color[color][SETTLEMENT]) - setup_nodes
            if new:
                expansion = next(iter(new))
    return expansion


def _preplaced_road_at(game: Game, color: Color, node: int) -> tuple[int, int] | None:
    """If ``node`` already has ``color``'s road (forced human line), return that edge."""
    try:
        node_i = int(node)
    except (TypeError, ValueError):
        return None
    for edge, owner in game.state.board.roads.items():
        if owner == color and node_i in edge:
            return tuple(sorted(edge))
    return None


def seed_playout(g: Game, seed: int) -> None:
    """Give one playout its own dice + dev deck.

    Catanatron seeds the *global* RNG when a Game is built, so copies of one base game
    in different pool workers would otherwise roll identical dice. Call this on every
    copy before playing it out (any local script that runs games in parallel too).
    """
    random.seed(seed)
    rng = random.Random(seed)
    g.random = rng
    g.state.random = rng
    deck = g.state.development_listdeck
    g.state.development_listdeck = rng.sample(deck, len(deck))


def _play_chunk(args):
    key, game, color, seeds = args
    wins = 0
    vp_total = 0
    per_seed = {}
    details = {}
    # Forced settle+road games already have the opening road before setup finishes.
    pre_road = _preplaced_road_at(game, color, key) if isinstance(key, int) else None
    for seed in seeds:
        g = game.copy()
        seed_playout(g, seed)
        setup, road = _finish_setup(g, color, seed)
        if road is None:
            road = pre_road
        expansion = _play_out(g, color, set(setup.get(color.value, ())))
        winner = g.winning_color()
        pkey = player_key(g.state, color)
        ps = g.state.player_state
        details[seed] = GameDetail(
            winner.value if winner else None,
            setup,
            road,
            expansion,
            cities=len(g.state.buildings_by_color[color][CITY]),
            settlements=len(g.state.buildings_by_color[color][SETTLEMENT]),
            longest_road=int(ps[f"{pkey}_HAS_ROAD"]),
            largest_army=int(ps[f"{pkey}_HAS_ARMY"]),
            vp_cards=ps[f"{pkey}_VICTORY_POINT_IN_HAND"],
        )
        won = winner == color
        wins += won
        vp = ps[f"{pkey}_ACTUAL_VICTORY_POINTS"]
        vp_total += vp
        per_seed[seed] = game_strength(won, vp)
    return key, wins, vp_total, len(seeds), per_seed, details


class Simulator:
    """Keeps one process pool alive for the whole session (spawning is slow on Windows)."""

    def __init__(self, workers: int | None = None):
        self.workers = workers if workers is not None else default_sim_workers()
        # Fixed hashing in workers so bots break ties the same way for every candidate,
        # which keeps "same seed" games comparable across candidates.
        os.environ["PYTHONHASHSEED"] = "0"
        # Lazy: do not spawn workers until the first evaluate (avoids idle RAM use).
        self._pool: ProcessPoolExecutor | None = None

    def _ensure_pool(self) -> ProcessPoolExecutor:
        if self._pool is None:
            self._pool = ProcessPoolExecutor(max_workers=self.workers)
        return self._pool

    def evaluate(
        self,
        games: dict[Hashable, Game],
        color: Color,
        seeds: list[int],
        progress: Progress | None = None,
        prior: dict[Hashable, PlayoutStats] | None = None,
    ) -> dict[Hashable, PlayoutStats]:
        """Play every game in `games` to the end once per seed (same seeds for all keys).

        ``prior`` (optional): resume mid-batch — skip seeds already present in each key's
        ``per_seed`` and start from those tallies.
        """
        # Mutate prior PlayoutStats in place when provided so mid-run checkpoint
        # snapshots (which close over the caller's dict) see live tallies.
        results = {
            key: (prior[key] if prior and key in prior else PlayoutStats())
            for key in games
        }
        tasks = []
        for key, game in games.items():
            have = set(results[key].per_seed)
            remaining = [s for s in seeds if s not in have]
            for i in range(0, len(remaining), CHUNK_SIZE):
                tasks.append((key, game, color, remaining[i : i + CHUNK_SIZE]))

        total = len(games) * len(seeds)
        done = sum(sum(1 for s in seeds if s in results[k].per_seed) for k in games)
        if progress:
            progress(done, total)
        if not tasks:
            return results
        pool = self._ensure_pool()
        futures = [pool.submit(_play_chunk, t) for t in tasks]
        for fut in as_completed(futures):
            key, wins, vp_total, n, per_seed, details = fut.result()
            results[key].merge(PlayoutStats(wins, vp_total, n, per_seed, details))
            done += n
            if progress:
                progress(done, total)
        return results

    def close(self) -> None:
        if self._pool is None:
            return
        # wait=True so workers actually exit; wait=False left orphans that OOMed the box.
        try:
            self._pool.shutdown(wait=True, cancel_futures=True)
        except TypeError:
            # Older Python without cancel_futures
            self._pool.shutdown(wait=True)
        self._pool = None
