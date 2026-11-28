"""Heuristic first-pick settlement + road (seat 1 in the snake draft)."""

from __future__ import annotations

from dataclasses import dataclass
from catanatron.models.board import Board, STATIC_GRAPH
from catanatron.models.enums import BRICK, ORE, SHEEP, WHEAT, WOOD
from catanatron.models.player import Color

from .board import build_port_map, pip_score

RESOURCE_WEIGHTS: dict[object, float] = {
    WOOD: 1.05,
    BRICK: 1.05,
    SHEEP: 0.85,
    WHEAT: 1.15,
    ORE: 1.20,
}

DIVERSITY_BONUS = {0: 0.0, 1: 0.0, 2: 0.04, 3: 0.10}

PORT_BONUS_MATCH = 0.12
PORT_BONUS_GENERIC = 0.04

PAIR_DIVERSITY_BONUS = {2: 0.03, 3: 0.06, 4: 0.09, 5: 0.12}


@dataclass(frozen=True)
class RoadPlan:
    edge: tuple[int, int]
    second_settlement: int
    pair_score: float


@dataclass(frozen=True)
class Seat1Recommendation:
    settlement: int
    road: tuple[int, int]
    second_settlement: int
    pair_score: float
    deny_adjusted: float
    opponent_best_if_denied: float
    settlement_score: float
    reasons: tuple[str, ...]
    runner_ups: tuple[tuple[int, float], ...]


def _normalize_resource(res) -> str | None:
    if res is None:
        return None
    text = str(res)
    if "." in text:
        text = text.split(".")[-1]
    return text.upper()


def _weighted_production(map_, node_id: int) -> float:
    counter = map_.node_production.get(node_id)
    if not counter:
        return 0.0
    total = 0.0
    for res, prob in counter.items():
        total += prob * RESOURCE_WEIGHTS.get(res, 1.0)
    return total


def _diversity_bonus(map_, node_id: int) -> float:
    counter = map_.node_production.get(node_id)
    if not counter:
        return 0.0
    kinds = sum(1 for p in counter.values() if p > 0)
    return DIVERSITY_BONUS.get(min(kinds, 3), 0.0)


def _port_bonus(map_, node_id: int) -> float:
    port_map = build_port_map(map_)
    port = port_map.get(node_id, "-")
    if port == "-":
        return 0.0
    if port == "3:1":
        return PORT_BONUS_GENERIC
    counter = map_.node_production.get(node_id)
    if not counter:
        return PORT_BONUS_GENERIC
    for res, prob in counter.items():
        if prob > 0 and _normalize_resource(res) == port:
            return PORT_BONUS_MATCH
    return PORT_BONUS_GENERIC * 0.5


def _concentration_penalty(map_, node_id: int) -> float:
    tiles = [t for t in map_.adjacent_tiles.get(node_id, []) if t.number]
    if len(tiles) < 2:
        return 0.0
    pip = pip_score(node_id, map_)
    if pip <= 0:
        return 0.0
    from .board import DICE_PROBAS

    shares = [DICE_PROBAS.get(t.number, 0) / pip for t in tiles]
    peak = max(shares)
    if peak > 0.55:
        return 0.08 * (peak - 0.55)
    return 0.0


def vertex_score(map_, node_id: int) -> float:
    """Single-settlement heuristic (weighted production + ports + diversity)."""
    if node_id not in map_.land_nodes:
        return 0.0
    base = _weighted_production(map_, node_id)
    return (
        base
        + _diversity_bonus(map_, node_id)
        + _port_bonus(map_, node_id)
        - _concentration_penalty(map_, node_id)
    )


def _pair_diversity_bonus(map_, n1: int, n2: int) -> float:
    kinds: set[str] = set()
    for nid in (n1, n2):
        counter = map_.node_production.get(nid)
        if not counter:
            continue
        for res, prob in counter.items():
            if prob > 0:
                name = _normalize_resource(res)
                if name:
                    kinds.add(name)
    return PAIR_DIVERSITY_BONUS.get(len(kinds), 0.15 if len(kinds) >= 5 else 0.0)


def pair_score(map_, first: int, second: int) -> float:
    return (
        vertex_score(map_, first)
        + vertex_score(map_, second)
        + _pair_diversity_bonus(map_, first, second)
    )


def _other_endpoint(edge: tuple[int, int], node: int) -> int:
    return edge[1] if edge[0] == node else edge[0]


def _second_homes_toward_road(
    trial: Board, settlement: int, edge: tuple[int, int], *, max_hops: int = 4
) -> list[int]:
    """Vertices still legal for a 2nd home, reachable in that road direction (distance rule)."""
    buildable = trial.board_buildable_ids
    mouth = _other_endpoint(edge, settlement)
    agenda = [mouth]
    visited = {settlement, mouth}
    found: list[int] = []

    for _ in range(max_hops):
        if not agenda:
            break
        next_agenda: list[int] = []
        for node in agenda:
            if node in buildable:
                found.append(node)
            for nb in STATIC_GRAPH.neighbors(node):
                if nb in visited:
                    continue
                visited.add(nb)
                next_agenda.append(nb)
        agenda = next_agenda
    return found


def best_road_plan(board: Board, settlement: int, color: Color = Color.RED) -> RoadPlan | None:
    """Best initial road + target second home along that branch."""
    trial = board.copy()
    trial.build_settlement(color, settlement, initial_build_phase=True)

    best: RoadPlan | None = None
    for edge in trial.buildable_edges(color):
        targets = _second_homes_toward_road(trial, settlement, edge)
        if not targets:
            continue
        n2 = max(targets, key=lambda n: pair_score(board.map, settlement, n))
        score = pair_score(board.map, settlement, n2)
        if best is None or score > best.pair_score:
            best = RoadPlan(edge=edge, second_settlement=n2, pair_score=score)
    return best


def _explain_pick(map_, settlement: int, second: int, opp_best: float) -> tuple[str, ...]:
    port_map = build_port_map(map_)
    lines: list[str] = []
    port = port_map.get(settlement, "-")
    if port != "-":
        lines.append(f"Port {port} on first home")
    counter = map_.node_production.get(settlement)
    if counter:
        top = sorted(counter.items(), key=lambda x: -x[1])[:3]
        prod = ", ".join(f"{_normalize_resource(r)}={p:.3f}" for r, p in top)
        lines.append(f"Weighted production at #{settlement}: {prod}")
    lines.append(f"Road aims at second home #{second} (pair synergy + diversity)")
    lines.append(f"After your pick, best single spot left for P2 ~ {opp_best:.3f} (deny factor)")
    return tuple(lines)


def recommend_seat1_first(board: Board, *, block_alpha: float = 0.3) -> Seat1Recommendation:
    """Seat 1, snake draft: first settlement + first road."""
    color = Color.RED
    map_ = board.map
    ranked: list[tuple[int, float, RoadPlan, float]] = []

    for node in board.buildable_node_ids(color, initial_build_phase=True):
        plan = best_road_plan(board, node, color)
        if plan is None:
            continue
        denied = board.copy()
        denied.build_settlement(color, node, initial_build_phase=True)
        opp_nodes = denied.buildable_node_ids(Color.BLUE, initial_build_phase=True)
        opp_best = (
            max(vertex_score(map_, n) for n in opp_nodes) if opp_nodes else 0.0
        )
        total = plan.pair_score - block_alpha * opp_best
        ranked.append((node, total, plan, opp_best))

    if not ranked:
        raise RuntimeError("No legal opening placements found")

    ranked.sort(key=lambda row: row[1], reverse=True)
    settlement, deny_adj, plan, opp_best = ranked[0]
    runners = tuple((n, sc) for n, sc, _, _ in ranked[1:4])

    return Seat1Recommendation(
        settlement=settlement,
        road=plan.edge,
        second_settlement=plan.second_settlement,
        pair_score=plan.pair_score,
        deny_adjusted=deny_adj,
        opponent_best_if_denied=opp_best,
        settlement_score=vertex_score(map_, settlement),
        reasons=_explain_pick(map_, settlement, plan.second_settlement, opp_best),
        runner_ups=runners,
    )