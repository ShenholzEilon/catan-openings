"""Recommend the master pick (settlement + road) for whoever is placing now."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from typing import Callable

from catanatron.game import Game
from catanatron.models.enums import SETTLEMENT, ActionType
from catanatron.models.player import Color
from catanatron.players.value import get_value_fn

from .board import build_port_map
from .lookahead import SetupOutlook, finish_setup
from .opening import pair_score, vertex_score
from .simulate import PlayoutStats, Simulator, assign_tested_seat

RESOURCE_ORDER = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
MIN_FINALISTS = 3
MAX_FINALISTS = 5
BOT_TOP = 3


def dots(number: int | None) -> int:
    return 6 - abs(7 - number) if number else 0


def node_dots(map_, node_id: int) -> int:
    return sum(dots(t.number) for t in map_.adjacent_tiles.get(node_id, []))


def node_resource_dots(map_, node_id: int) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in map_.adjacent_tiles.get(node_id, []):
        if t.resource is not None:
            out[str(t.resource)] = out.get(str(t.resource), 0) + dots(t.number)
    return out


def node_tiles_text(map_, node_id: int) -> str:
    parts = []
    for t in map_.adjacent_tiles.get(node_id, []):
        if t.resource is None:
            parts.append("desert")
        else:
            parts.append(f"{t.resource} {t.number}")
    return ", ".join(parts) or "-"


def resource_supply(map_) -> dict[str, int]:
    """Total dots per resource on the whole board."""
    supply = {r: 0 for r in RESOURCE_ORDER}
    for tile in map_.land_tiles.values():
        if tile.resource is not None:
            supply[str(tile.resource)] += dots(tile.number)
    return supply


def scarce_resources(supply: dict[str, int]) -> list[str]:
    """Resources at 75% of the board average or less, scarcest first.

    A resource that is merely tied for the lowest supply is not scarce. Brick at 10 dots
    when wheat is also 10, and the average is about 12, is an ordinary resource.
    """
    average = sum(supply.values()) / len(supply)
    scarce = [r for r in RESOURCE_ORDER if supply[r] <= 0.75 * average]
    return sorted(scarce, key=lambda r: supply[r])


def own_settlements(game: Game, color: Color) -> list[int]:
    return list(game.state.buildings_by_color[color][SETTLEMENT])


@dataclass
class CandidateResult:
    node: int
    stats: PlayoutStats
    dots: int
    tiles: str
    port: str
    finalist: bool
    tags: tuple[str, ...]


@dataclass
class PickRecommendation:
    pick_number: int
    color: Color
    seat: int
    settlement: int
    road: tuple[int, int]
    candidates: list[CandidateResult]
    top_dots_node: int
    bot_choice_node: int
    seeds: list[int]
    first_round: int
    bot_road: tuple[int, int]
    tied: list[int]  # finalists close to the shown line (score tie, and win rates within 8 points)
    outlook: SetupOutlook  # how the rest of the setup plays out after this pick
    road_tested: dict  # road -> win tallies from settlement sims (no bake-off)
    strategies: dict  # strategies.grade_board report, plus "master_fit" for the chosen corner


def _actions_of(game: Game, action_type: ActionType):
    return [a for a in game.playable_actions if a.action_type == action_type]


def _bot_ranking(game: Game, color: Color, settle_actions: dict) -> list[int]:
    """Legal corners ordered by the bot's own value function (its first choice first)."""
    value_fn = get_value_fn("base_fn", None)
    scores = {}
    for node, action in settle_actions.items():
        g = game.copy()
        g.execute(action)
        scores[node] = value_fn(g, color)
    return sorted(scores, key=lambda n: -scores[n])


def _shortlist(
    game: Game,
    color: Color,
    legal: list[int],
    n_candidates: int,
    bot_ranking: list[int],
    strategy_champions: dict[str, int],
    force_nodes: list[int] | None = None,
):
    """Top corners by heuristic plus deliberately non-obvious options, each tagged with why it is in."""
    map_ = game.state.board.map
    port_map = build_port_map(map_)
    mine = own_settlements(game, color)
    if mine:
        score = lambda n: pair_score(map_, mine[0], n)  # noqa: E731
    else:
        score = lambda n: vertex_score(map_, n)  # noqa: E731

    tags: dict[int, list[str]] = {}
    legal_set = set(legal)

    def add(node: int | None, tag: str) -> None:
        if node is not None:
            tags.setdefault(node, []).append(tag)

    for n in sorted(legal, key=score, reverse=True)[:n_candidates]:
        add(n, "top by formula")
    top_dots = max(node_dots(map_, n) for n in legal)
    for n in legal:
        if node_dots(map_, n) >= top_dots - 1:
            add(n, "most dots")
    add(bot_ranking[0], "bot's choice")
    for n in bot_ranking[1:BOT_TOP]:
        add(n, f"bot's top {BOT_TOP}")
    for name, n in strategy_champions.items():
        add(n, f"best {name} plan")

    for scarce in scarce_resources(resource_supply(map_)):
        scarce_nodes = [n for n in legal if node_resource_dots(map_, n).get(scarce, 0) >= 3]
        if scarce_nodes:
            add(max(scarce_nodes, key=lambda n: (node_resource_dots(map_, n)[scarce], node_dots(map_, n))), f"best {scarce}")

    port_nodes = [n for n in legal if n in port_map and node_dots(map_, n) >= 5]
    if port_nodes:
        add(max(port_nodes, key=score), "best port")

    if mine:
        have = set(node_resource_dots(map_, mine[0]))
        missing = [r for r in RESOURCE_ORDER if r not in have]
        if missing:
            add(
                max(
                    legal,
                    key=lambda n: (
                        sum(node_resource_dots(map_, n).get(r, 0) for r in missing),
                        node_dots(map_, n),
                    ),
                ),
                "fills gaps",
            )
    for n in force_nodes or ():
        if n in legal_set:
            add(n, "human line")
    return {n: tuple(t) for n, t in tags.items()}


def _apply_forced_road(game: Game, node: int, road: tuple[int, int] | list[int]) -> None:
    """After a settlement at ``node``, place ``road`` if it is still legal."""
    want = tuple(sorted(int(x) for x in road))
    roads = [a for a in game.playable_actions if a.action_type == ActionType.BUILD_ROAD]
    road_action = next((a for a in roads if tuple(sorted(a.value)) == want), None)
    if road_action is None:
        legal = sorted(tuple(sorted(a.value)) for a in roads)
        raise ValueError(f"forced road {want} not legal after settling {node}; legal={legal}")
    game.execute(road_action)


def recommend_pick(
    game: Game,
    sim: Simulator,
    *,
    pick_number: int,
    n_candidates: int = 9,
    n_games: int = 90,
    round1_games: int | None = None,
    round2_games: int | None = None,
    round2_top: int = 4,
    rng: random.Random | None = None,
    status: Callable[[str], None] | None = None,
    force_nodes: list[int] | None = None,
    force_roads: dict[int, tuple[int, int] | list[int]] | None = None,
    on_playouts: Callable[[int, dict], None] | None = None,
    resume_state: dict | None = None,
) -> PickRecommendation:
    """Round 1 for every shortlisted corner; round 2 deepens finalists.

    Trainer (default): round 1 is ``max(10, n_games // 3)``; tied/near leaders (3–5),
    strategy champs, and ``force_nodes`` get the remaining games.

    Calibration can pass ``round1_games`` + ``round2_games``: every shortlist corner
    plays round 1, then the top ``round2_top`` (default 4) plus any ``force_nodes``
    play ``round2_games`` more on fresh dice.

    ``force_roads``: optional ``{node: edge}`` — after forcing that settlement, also place
    that road before playouts (other candidates still pick roads via the bot). Used so a
    recorded human line is scored as settle+road, not settle+bot-road.

    ``resume_state`` continues a mid-pick calibration checkpoint (same seeds/shortlist/stats).
    ``on_playouts(n, snapshot)`` reports cumulative playouts in this pick plus a resume snapshot.
    """
    rng = rng or random.Random()
    status = status or (lambda _msg: None)
    state = game.state
    map_ = state.board.map
    color = state.current_color()
    seat = state.colors.index(color) + 1
    assign_tested_seat(game, color)
    port_map = build_port_map(map_)

    settle_actions = {a.value: a for a in _actions_of(game, ActionType.BUILD_SETTLEMENT)}
    legal_nodes = list(settle_actions)
    top_dots_node = max(legal_nodes, key=lambda n: (node_dots(map_, n), vertex_score(map_, n)))
    from .strategies import champions, grade_board, master_fit

    resuming = bool(resume_state) and int(resume_state.get("pick", -1)) == pick_number
    strategy_champions: dict = {}
    if resuming:
        status("resuming mid-pick from checkpoint…")
        first_round = int(resume_state["first_round"])
        extra_round = int(resume_state.get("extra_round", max(0, n_games - first_round)))
        n_games = first_round + extra_round
        seeds = [int(s) for s in resume_state["seeds"]]
        shortlist = [int(n) for n in resume_state["shortlist"]]
        tagged = {int(k): tuple(v) for k, v in (resume_state.get("tags") or {}).items()}
        for n in shortlist:
            tagged.setdefault(n, ("resume",))
        forced = [int(n) for n in resume_state.get("forced") or (force_nodes or ()) if int(n) in settle_actions]
        stats = {
            int(k): PlayoutStats.from_checkpoint(v)
            for k, v in (resume_state.get("stats") or {}).items()
        }
        finalists = (
            [int(n) for n in resume_state["finalists"]]
            if resume_state.get("finalists") is not None
            else None
        )
        round1_complete = bool(resume_state.get("round1_complete"))
        bot_ranking = shortlist[:]
        bot_choice_node = bot_ranking[0] if bot_ranking else legal_nodes[0]
        strategy_report = {"resumed": True}
    else:
        status(f"ranking {len(legal_nodes)} legal corners…")
        bot_ranking = _bot_ranking(game, color, settle_actions)
        bot_choice_node = bot_ranking[0]
        status("grading strategies…")
        strategy_report = grade_board(game, color, pick_number, legal_nodes)
        strategy_champions = champions(strategy_report)
        forced = [n for n in (force_nodes or ()) if n in settle_actions]
        tagged = _shortlist(
            game, color, legal_nodes, n_candidates, bot_ranking, strategy_champions, force_nodes=forced
        )
        shortlist = list(tagged)

        explicit_rounds = round1_games is not None and round2_games is not None
        if explicit_rounds:
            first_round = max(1, int(round1_games))
            extra_round = max(0, int(round2_games))
            n_games = first_round + extra_round
        else:
            first_round = max(10, n_games // 3)
            extra_round = max(0, n_games - first_round)

        seeds = [rng.getrandbits(64) for _ in range(n_games)]
        stats = {}
        finalists = None
        round1_complete = False

    roads_by_node: dict[int, tuple[int, int] | list[int]] = {}
    if isinstance(force_roads, dict):
        roads_by_node = {int(k): v for k, v in force_roads.items()}
    elif resuming and isinstance(resume_state, dict) and resume_state.get("force_roads"):
        roads_by_node = {int(k): v for k, v in (resume_state.get("force_roads") or {}).items()}

    settle_games = {}
    for node in shortlist:
        if node not in settle_actions:
            raise ValueError(f"resume shortlist node {node} not legal now")
        g = game.copy()
        g.execute(settle_actions[node])
        if node in roads_by_node:
            _apply_forced_road(g, node, roads_by_node[node])
        settle_games[node] = g
        stats.setdefault(node, PlayoutStats())

    def make_snapshot(phase: str, *, round1_done: bool, finals: list[int] | None) -> dict:
        return {
            "pick": pick_number,
            "phase": phase,
            "seeds": list(seeds),
            "first_round": first_round,
            "extra_round": extra_round,
            "shortlist": list(shortlist),
            "tags": {str(n): list(tagged.get(n, ())) for n in shortlist},
            "finalists": list(finals) if finals is not None else None,
            "forced": list(forced),
            "force_roads": {str(n): list(roads_by_node[n]) for n in roads_by_node if n in settle_games},
            "round1_complete": round1_done,
            "stats": {str(n): stats[n].to_checkpoint() for n in stats},
        }

    def emit_progress(label: str, done: int, total: int, offset: int, phase: str, finals, round1_done: bool) -> None:
        status(f"{label}: {done}/{total} games")
        if on_playouts is not None:
            on_playouts(offset + done, make_snapshot(phase, round1_done=round1_done, finals=finals))

    if not round1_complete:
        status(f"round 1: starting ({len(shortlist)} corners, {first_round} games each)")
        stats = sim.evaluate(
            settle_games,
            color,
            seeds[:first_round],
            prior=stats,
            progress=lambda d, t: emit_progress(
                f"round 1 ({len(shortlist)} corners)", d, t, 0, "round1", None, False
            ),
        )
        round1_complete = True

    by_round1 = sorted(shortlist, key=lambda n: stats[n].sort_key(), reverse=True)
    explicit_rounds = round1_games is not None and round2_games is not None
    # Resume checkpoints from calibration always used top-N finalists.
    use_calibration_finalists = explicit_rounds or (
        resuming and resume_state is not None and "extra_round" in resume_state
    )
    if finalists is None:
        if use_calibration_finalists:
            finalists = by_round1[: max(1, int(round2_top))]
            finalists += [n for n in by_round1 if n in forced and n not in finalists]
        else:
            leader = stats[by_round1[0]]
            finalists = [n for n in by_round1 if leader.tied_with(stats[n])][:MAX_FINALISTS]
            finalists += [n for n in by_round1 if n not in finalists][: max(0, MIN_FINALISTS - len(finalists))]
            finalists += [n for n in by_round1 if n in strategy_champions.values() and n not in finalists]
            finalists += [n for n in by_round1 if n in forced and n not in finalists]
    else:
        finalists = list(finalists)
        finalists += [n for n in by_round1 if n in forced and n not in finalists]

    round1_playouts = len(shortlist) * first_round
    if extra_round > 0 and finalists:
        status(f"round 2: starting ({len(finalists)} finalists, {extra_round} games each)")
        more = sim.evaluate(
            {n: settle_games[n] for n in finalists},
            color,
            seeds[first_round:],
            prior={n: stats[n] for n in finalists},
            progress=lambda d, t: emit_progress(
                f"round 2 ({len(finalists)} finalists)",
                d,
                t,
                round1_playouts,
                "round2",
                finalists,
                True,
            ),
        )
        for n in finalists:
            stats[n] = more[n]

    def ranked(nodes):
        return sorted(nodes, key=lambda n: stats[n].sort_key(), reverse=True)

    order = ranked(finalists) + ranked(n for n in shortlist if n not in finalists)
    candidates = [
        CandidateResult(
            node=n,
            stats=stats[n],
            dots=node_dots(map_, n),
            tiles=node_tiles_text(map_, n),
            port=port_map.get(n, "-"),
            finalist=n in finalists,
            tags=tuple(tagged.get(n, ())),
        )
        for n in order
    ]
    best_node = order[0]

    # Road: forced human road wins; else the opening road that won most in these sims.
    # Forced roads are already on settle_games[node], so GameDetail.road is often None —
    # never fall back to sorted(decide().value) when value is None / not a road.
    status("choosing the road (most wins in settlement sims)")
    after_settle = settle_games[best_node]
    color_name = color.value
    win_by_road: Counter[tuple[int, int]] = Counter()
    games_by_road: Counter[tuple[int, int]] = Counter()
    for det in stats[best_node].details.values():
        if det.road is None:
            continue
        games_by_road[det.road] += 1
        if det.winner == color_name:
            win_by_road[det.road] += 1

    def _road_already_on_board(g: Game, node: int) -> tuple[int, int] | None:
        for edge, owner in g.state.board.roads.items():
            if owner == color and node in edge:
                return tuple(sorted(edge))
        return None

    if best_node in roads_by_node:
        road = tuple(sorted(int(x) for x in roads_by_node[best_node]))
    elif win_by_road:
        road = max(
            win_by_road,
            key=lambda r: (
                win_by_road[r],
                win_by_road[r] / games_by_road[r],
                games_by_road[r],
                r,
            ),
        )
    elif games_by_road:
        road = games_by_road.most_common(1)[0][0]
    else:
        road = _road_already_on_board(after_settle, best_node)
        if road is None:
            legal = [
                a
                for a in after_settle.playable_actions
                if a.action_type == ActionType.BUILD_ROAD and a.value is not None
            ]
            if not legal:
                raise ValueError(f"no road to choose after settling {best_node}")
            chosen = after_settle.state.current_player().decide(after_settle, legal)
            if chosen.action_type == ActionType.BUILD_ROAD and chosen.value is not None:
                road = tuple(sorted(chosen.value))
            else:
                road = tuple(sorted(legal[0].value))
    bot_road = road
    road_game = after_settle.copy()
    if _road_already_on_board(road_game, best_node) != road:
        road_game.execute(
            next(
                a
                for a in road_game.playable_actions
                if a.action_type == ActionType.BUILD_ROAD
                and tuple(sorted(a.value)) == road
            )
        )
    outlook = finish_setup(road_game, color)
    road_stats = {
        r: PlayoutStats(wins=win_by_road[r], games=games_by_road[r])
        for r in games_by_road
    }
    shown = stats[best_node]
    tied = [n for n in order[1:] if n in finalists and shown.close_to(stats[n])]
    if "strategies" in strategy_report:
        strategy_report["master_fit"] = master_fit(strategy_report, best_node)
    else:
        strategy_report["master_fit"] = {}

    return PickRecommendation(
        pick_number=pick_number,
        color=color,
        seat=seat,
        settlement=best_node,
        road=road,
        candidates=candidates,
        top_dots_node=top_dots_node,
        bot_choice_node=bot_choice_node,
        seeds=seeds,
        first_round=first_round,
        bot_road=bot_road,
        tied=tied,
        outlook=outlook,
        road_tested=road_stats,
        strategies=strategy_report,
    )


def legal_settlements(game: Game) -> list[int]:
    return sorted(a.value for a in _actions_of(game, ActionType.BUILD_SETTLEMENT))


def game_after_settlement(game: Game, settlement: int) -> Game:
    g = game.copy()
    for action in _actions_of(g, ActionType.BUILD_SETTLEMENT):
        if action.value == settlement:
            g.execute(action)
            return g
    raise ValueError(f"Settlement {settlement} is not legal now")


def legal_roads(game: Game, settlement: int) -> list[tuple[int, int]]:
    g = game_after_settlement(game, settlement)
    return sorted(tuple(sorted(a.value)) for a in _actions_of(g, ActionType.BUILD_ROAD))


def apply_pick(game: Game, settlement: int, road: tuple[int, int]) -> None:
    for action in _actions_of(game, ActionType.BUILD_SETTLEMENT):
        if action.value == settlement:
            game.execute(action)
            break
    else:
        raise ValueError(f"Settlement {settlement} is not legal now")
    for action in _actions_of(game, ActionType.BUILD_ROAD):
        if tuple(sorted(action.value)) == tuple(sorted(road)):
            game.execute(action)
            return
    raise ValueError(f"Road {road} is not legal now")
