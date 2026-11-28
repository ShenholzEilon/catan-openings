"""Look past the current pick: which corners survive the rest of the setup, and where a road leads."""

from __future__ import annotations

import random
from dataclasses import dataclass

from catanatron.game import Game
from catanatron.models.board import STATIC_GRAPH
from catanatron.models.enums import ActionType
from catanatron.models.player import Color
from .board import build_port_map
from .simulate import SETUP_EPSILON, noisy_setup_choice


PROJECTION_RUNS = 5


@dataclass
class SetupOutlook:
    runs: int
    open_after: dict[int, int]  # corner -> in how many runs it is still buildable once everyone has placed
    open_at_next: dict[int, int] | None  # corner -> runs in which it is open at `color`'s next settlement
    taken_by: dict[int, Color]  # corner -> who builds on or next to it, in the exact (bots' first choice) run
    opponent_settlements: list[set[int]]  # per run: settlements other players built during the rest of the setup

    @property
    def leftovers(self) -> set[int]:
        """Corners still open in most runs."""
        return {n for n, k in self.open_after.items() if 2 * k > self.runs}

    @property
    def next_options(self) -> list[int] | None:
        if self.open_at_next is None:
            return None
        return [n for n, k in self.open_at_next.items() if 2 * k > self.runs]


def _one_setup(game: Game, color: Color, rng: random.Random | None):
    g = game.copy()
    before = set(g.state.board.buildings)
    next_options = None
    while g.state.is_initial_build_phase and g.winning_color() is None:
        if next_options is None and g.state.current_color() == color:
            settle = [a.value for a in g.playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settle:
                next_options = settle
        if rng is None:
            g.execute(g.state.current_player().decide(g, g.playable_actions))
        else:
            g.execute(noisy_setup_choice(g, rng, SETUP_EPSILON))
    board = g.state.board
    new = {node: c for node, (c, _kind) in board.buildings.items() if node not in before}
    return set(board.board_buildable_ids), next_options, new


def finish_setup(game: Game, color: Color) -> SetupOutlook:
    """Let the bots play the remaining setup placements on copies of `game`: once with their first
    choices, and PROJECTION_RUNS - 1 more times with some 2nd/3rd choices mixed in."""
    open_after: dict[int, int] = {}
    open_at_next: dict[int, int] | None = None
    taken_by: dict[int, Color] = {}
    opponents: list[set[int]] = []
    for i in range(PROJECTION_RUNS):
        rng = None if i == 0 else random.Random(1000 + i)
        buildable, next_options, new = _one_setup(game, color, rng)
        for n in buildable:
            open_after[n] = open_after.get(n, 0) + 1
        if next_options is not None:
            open_at_next = open_at_next if open_at_next is not None else {}
            for n in next_options:
                open_at_next[n] = open_at_next.get(n, 0) + 1
        if i == 0:
            for node, c in new.items():
                for m in (node, *STATIC_GRAPH.neighbors(node)):
                    taken_by.setdefault(m, c)
        opponents.append({n for n, c in new.items() if c != color})
    return SetupOutlook(PROJECTION_RUNS, open_after, open_at_next, taken_by, opponents)


def road_reach(settlement: int, road: tuple[int, int]) -> dict[int, int]:
    """Corners reachable through this road -> roads needed from the settlement (2 or 3)."""
    far = road[1] if road[0] == settlement else road[0]
    blocked = {settlement} | set(STATIC_GRAPH.neighbors(settlement))
    reach: dict[int, int] = {}
    frontier = [far]
    for roads in (2, 3):
        nxt = []
        for node in frontier:
            for m in STATIC_GRAPH.neighbors(node):
                if m != settlement and m != far and m not in reach:
                    nxt.append(m)
                    if m not in blocked:
                        reach[m] = roads
        frontier = nxt
    return reach


def port_bonus(port: str, settlement_res: dict[str, int]) -> float:
    """Value of a port to a player whose settlement produces `settlement_res` (dots per resource),
    in the same units as dots: a matching 2:1 port is worth about a 6 or 8 hex."""
    if port == "3:1":
        return 2.0
    # A 2:1 port only pays when the settlement actually produces that resource often.
    return 3.0 if settlement_res.get(port, 0) >= 4 else 0.5


def target_value(map_, settlement: int, node: int, roads: int) -> float:
    """How attractive `node` is as the next settlement, `roads` roads away from `settlement`."""
    from .master import node_dots, node_resource_dots

    port = build_port_map(map_).get(node)
    bonus = port_bonus(port, node_resource_dots(map_, settlement)) if port else 0.0
    return node_dots(map_, node) - 2 * (roads - 2) + bonus


def road_value(map_, settlement: int, road: tuple[int, int], outlook: SetupOutlook) -> float | None:
    """How good the best corner this road leads to is, weighted by how often it survives the setup."""
    reach = road_reach(settlement, road)
    values = [
        target_value(map_, settlement, n, reach[n]) * outlook.open_after[n] / outlook.runs
        for n in reach
        if outlook.open_after.get(n)
    ]
    return max(values, default=None)


def road_options(
    after_settlement: Game, settlement: int, bot_road: tuple[int, int]
) -> list[tuple[float | None, tuple[int, int], SetupOutlook]]:
    """Every legal road with the setup projection that follows it, best target first.

    The bot's road comes first when values tie.
    """
    map_ = after_settlement.state.board.map
    color = after_settlement.state.current_color()
    options = []
    for action in after_settlement.playable_actions:
        if action.action_type != ActionType.BUILD_ROAD:
            continue
        road = tuple(sorted(action.value))
        g = after_settlement.copy()
        g.execute(action)
        outlook = finish_setup(g, color)
        options.append((road_value(map_, settlement, road, outlook), road, outlook))
    options.sort(key=lambda o: (o[0] is not None, o[0] or 0, o[1] == bot_road), reverse=True)
    return options


def choose_road(
    after_settlement: Game, settlement: int, bot_road: tuple[int, int]
) -> tuple[tuple[int, int], SetupOutlook]:
    """The road toward the best corner that will still be open once everyone has placed.

    Falls back to the bot's road when no direction leads to a surviving corner.
    """
    options = road_options(after_settlement, settlement, bot_road)
    _value, road, outlook = options[0] if options[0][0] is not None else next(o for o in options if o[1] == bot_road)
    return road, outlook
