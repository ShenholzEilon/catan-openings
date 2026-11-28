"""Grade every corner for each master opening strategy, from what is visible on the board.

A grade only compares corners inside one strategy. Which strategy is best on a board is decided
by simulating each strategy's best corner (its champion), not by comparing grades across
strategies. Weights live in strategy_weights.json; STRATEGIES.md explains every feature.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from catanatron.game import Game
from catanatron.models.board import STATIC_GRAPH
from catanatron.models.enums import SETTLEMENT, CITY

from .board import build_port_map
from .lookahead import road_reach

WEIGHTS_PATH = Path(__file__).parent / "strategy_weights.json"
RESOURCES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
PICKS_PER_BOARD = 8
REAL = 3  # dots of a resource that count as real production
GOOD_CORNER = 7  # dots for a corner worth expanding to

LABELS = {
    "ows": "Ore-wheat-sheep (cities and development cards)",
    "city": "City (heavy ore + brick or wheat)",
    "wheat_engine": "Wheat engine (heavy wheat for cities / cards)",
    "army": "Army (heavy sheep for knights / development cards)",
    "settlement": "Settlement (brick + wheat to expand)",
    "wood_brick": "Wood-brick (roads and expansion)",
    "scarce": "Scarce resource (hold it and block it)",
    "port": "Port (heavy production + matching port)",
}

# Wheat engine: enough wheat that the corner is a food plan, not a token pip.
WHEAT_ENGINE_MIN = 5
# Army / sheep-engine: enough sheep that knights are the plan (dual sheep or a fat dump).
ARMY_SHEEP_MIN = 5
# City: enough ore that upgrading is the plan (double ore or a fat dump).
CITY_ORE_MIN = 5


def load_weights() -> dict[str, dict[str, float]]:
    data = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _dots(number: int | None) -> int:
    return 6 - abs(7 - number) if number else 0


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass
class Board:
    """Everything a grade needs that does not depend on the corner."""

    map_: object
    legal: set[int]
    mine: list[int]  # own settlements already placed
    placements_before_next: int
    supply: dict[str, int]
    lowest: list[str]
    scarce: list[str]
    max_dots: int
    port_map: dict[int, str]
    roads_taken: set[tuple[int, int]]

    def res(self, node: int) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.map_.adjacent_tiles.get(node, []):
            if t.resource is not None:
                out[str(t.resource)] = out.get(str(t.resource), 0) + _dots(t.number)
        return out

    def dots(self, node: int) -> int:
        return sum(_dots(t.number) for t in self.map_.adjacent_tiles.get(node, []))

    def numbers(self, node: int) -> list[int]:
        return [t.number for t in self.map_.adjacent_tiles.get(node, []) if t.number]


def placements_before_next(pick: int) -> int:
    """Settlements the other seats place before this seat's next settlement (setup only)."""
    return 8 - 2 * pick if pick <= 4 else PICKS_PER_BOARD - pick


def board_facts(game: Game, color, pick: int, legal: list[int]) -> Board:
    map_ = game.state.board.map
    supply = {r: 0 for r in RESOURCES}
    for tile in map_.land_tiles.values():
        if tile.resource is not None:
            supply[str(tile.resource)] += _dots(tile.number)
    average = sum(supply.values()) / len(supply)
    low = min(supply.values())
    mine = list(game.state.buildings_by_color[color][SETTLEMENT]) + list(
        game.state.buildings_by_color[color][CITY]
    )
    taken = set()
    for edge in game.state.board.roads:
        taken.add(tuple(sorted(edge)))
    facts = Board(
        map_=map_,
        legal=set(legal),
        mine=mine,
        placements_before_next=placements_before_next(pick),
        supply=supply,
        lowest=[r for r in RESOURCES if supply[r] == low],
        scarce=sorted((r for r in RESOURCES if supply[r] <= 0.75 * average), key=lambda r: supply[r]),
        max_dots=1,
        port_map=build_port_map(map_),
        roads_taken=taken,
    )
    facts.max_dots = max((facts.dots(n) for n in legal), default=1) or 1
    return facts


class CornerView:
    """One corner and one road, with the board facts every strategy reads."""

    def __init__(self, b: Board, node: int, road: tuple[int, int]):
        self.b = b
        self.node = node
        self.road = road
        self.own = b.res(node)
        self.combined = dict(self.own)
        for n in b.mine:
            for r, d in b.res(n).items():
                self.combined[r] = self.combined.get(r, 0) + d
        self.dots = b.dots(node)
        gone = {node, *STATIC_GRAPH.neighbors(node)}
        self.after = [n for n in b.legal if n not in gone]
        self.demand = self._demand()
        self.reach = road_reach(node, road)
        self.available = [
            n for n in self.reach
            if self.reach[n] == 2 and n in b.legal and n not in gone and self.is_available(n)
        ]
        self.good_available = [n for n in self.available if b.dots(n) >= GOOD_CORNER]

    def _demand(self) -> set[int]:
        """Corners other seats are assumed to take before this seat's next settlement.

        Snake cascade: each of the next `placements_before_next` placements picks the richest
        still-legal corner (after prior takes remove a node + its neighbors). Blunter than a
        full multi-strategy draft, but re-ranks after each take instead of freezing today's top-k.
        """
        k = self.b.placements_before_next
        if k <= 0 or not self.after:
            return set()
        free = set(self.after)
        taken: set[int] = set()
        for _ in range(k):
            if not free:
                break
            pick = max(free, key=lambda n: (self.b.dots(n), -n))
            taken.add(pick)
            free.discard(pick)
            free -= set(STATIC_GRAPH.neighbors(pick))
        return taken

    def is_available(self, n: int) -> bool:
        """Assumed available: not taken in the snake before your #2, and not next to a taken spot."""
        if n in self.demand:
            return False
        return not any(m in self.demand and m != self.node for m in STATIC_GRAPH.neighbors(n))

    def followup(self, resource: str) -> float:
        """1 if a good corner down this road has it, 0.5 if it is spread out for the second
        settlement, 0 if it is risky."""
        if any(self.b.res(n).get(resource, 0) >= REAL for n in self.good_available):
            return 1.0
        if self.b.placements_before_next <= 0 or resource in self.b.scarce:
            return 0.0
        good = [
            n for n in self.after
            if self.b.res(n).get(resource, 0) >= REAL and self.b.dots(n) >= GOOD_CORNER
        ]
        covered = set(self.demand)
        for spot in self.demand:
            covered.update(STATIC_GRAPH.neighbors(spot))
        safe = [n for n in good if n not in covered]
        apart = [n for n in safe if not any(m in safe for m in STATIC_GRAPH.neighbors(n))]
        return 0.5 if len(safe) >= 2 and (len(apart) >= 2 or len(safe) >= 3) else 0.0

    def best_second(self) -> int | None:
        """Best *assumed* good corner two roads down this road (board-visible demand filter).

        None if no good assumed-available corner — we do not invent opens.
        """
        if not self.good_available:
            return None
        return max(self.good_available, key=lambda n: (self.b.dots(n), -n))

    def setup_available(self) -> list[int]:
        """Good corners assumed free for the *setup* second settlement — anywhere legal.

        Unlike `good_available` (down this road only), snake-draft #2 can be elsewhere on the
        board. Still demand-filtered and not adjacent to the first pick.
        """
        return [
            n
            for n in self.after
            if self.b.dots(n) >= GOOD_CORNER and self.is_available(n)
        ]

    def best_setup_second(self) -> int | None:
        """Best assumed-available good corner for setup #2 (board-wide, not only down the road)."""
        cands = self.setup_available()
        if not cands:
            return None
        return max(cands, key=lambda n: (self.b.dots(n), -n))

    def setup_covers(self, resource: str) -> bool:
        """True if some assumed-available setup #2 has real production of `resource`."""
        return any(self.b.res(n).get(resource, 0) >= REAL for n in self.setup_available())

    def setup_complete(self, need: list[str]) -> float:
        """Best single setup #2: fraction of needed resources it covers (1 if nothing needed)."""
        if not need:
            return 1.0
        cands = self.setup_available()
        if not cands:
            return 0.0
        best = max(
            sum(1 for r in need if self.b.res(n).get(r, 0) >= REAL) for n in cands
        )
        return best / len(need)

    def path_or_setup(self, resource: str) -> float:
        """Best of road-followup and setup-#2 coverage for one resource."""
        if self.combined.get(resource, 0) >= REAL:
            return 1.0
        road = self.followup(resource)
        setup = 1.0 if self.setup_covers(resource) else 0.0
        return max(road, setup)

    def road_covers(self, resource: str) -> float:
        """Does *this* opening road expand into real `resource`?

        1.0 — far end of the road produces it (direction into that hex; the far vertex is often
        illegal/adjacent or snake-contested as a settle, but the road still points at the resource),
        or a good assumed-free corner two roads down this road has it.
        0.5 — only a thin (non-good) assumed-free spot down this road has it.
        0.0 — this road does not cover it (setup #2 elsewhere does not count here).
        """
        if self.combined.get(resource, 0) >= REAL:
            return 1.0
        far = self.road[0] if self.road[1] == self.node else self.road[1]
        if self.b.res(far).get(resource, 0) >= REAL:
            return 1.0
        if any(self.b.res(n).get(resource, 0) >= REAL for n in self.good_available):
            return 1.0
        if any(self.b.res(n).get(resource, 0) >= REAL for n in self.available):
            return 0.5
        return 0.0

    def block_strong(self) -> float:
        """Deny/block: share of strong legal corners this settle removes (node + neighbors).

        Masters often take a spot that also kills a rival cluster — not only for own pips.
        """
        # "Strong" = within 3 dots of the richest legal corner (or GOOD_CORNER floor).
        cutoff = max(GOOD_CORNER, self.b.max_dots - 3)
        strong = [n for n in self.b.legal if self.b.dots(n) >= cutoff]
        if len(strong) < 3:
            strong = sorted(self.b.legal, key=lambda n: (-self.b.dots(n), n))[:8]
        if not strong:
            return 0.0
        gone = {self.node, *STATIC_GRAPH.neighbors(self.node)}
        blocked = [n for n in strong if n in gone]
        total = sum(self.b.dots(n) for n in strong) or 1
        return _clip(sum(self.b.dots(n) for n in blocked) / total)

    def second_pick_feats(self) -> dict[str, float]:
        """Pair-plan features from the assumed second settlement down this road.

        `pair_complete` / `number_spread` need a *good* assumed second. `road_port` /
        `road_scarce` still give soft 0.5 from any available spot down the road (thin port
        hexes used to be wiped when best_second was missing).
        """
        second = self.best_second()
        pair_complete = 0.0
        number_spread = 0.0
        if second is not None:
            here = self.own
            there = self.b.res(second)
            # How many *new* real resources the assumed second adds (capped at 3), not
            # "fraction of everything missing" — a strong specialized first pick still lacks many.
            gains = sum(
                1 for r in RESOURCES if here.get(r, 0) < REAL and there.get(r, 0) >= REAL
            )
            pair_complete = _clip(gains / 3)

            def _nums(node: int) -> set[int]:
                return {
                    t.number
                    for t in self.b.map_.adjacent_tiles.get(node, [])
                    if t.number and t.number not in (2, 12)
                }

            first_nums, second_nums = _nums(self.node), _nums(second)
            number_spread = _clip(len(second_nums - first_nums) / 3)

        if second is not None and second in self.b.port_map:
            road_port = 1.0
        elif any(n in self.b.port_map for n in self.available):
            road_port = 0.5
        else:
            road_port = 0.0

        if (
            second is not None
            and self.b.scarce
            and any(self.b.res(second).get(r, 0) >= REAL for r in self.b.scarce)
        ):
            road_scarce = 1.0
        elif self.b.scarce and any(
            self.b.res(n).get(r, 0) >= REAL for n in self.available for r in self.b.scarce
        ):
            road_scarce = 0.5
        else:
            road_scarce = 0.0

        return {
            "pair_complete": pair_complete,
            "number_spread": number_spread,
            "road_port": road_port,
            "road_scarce": road_scarce,
        }


def _with_second(
    v: CornerView,
    feats: dict[str, float],
    setup_need: list[str] | None = None,
) -> dict[str, float]:
    """Merge road-second features, deny/block, and optional setup-style #2 coverage."""
    out = dict(feats)
    out.update(v.second_pick_feats())
    out["block_strong"] = v.block_strong()
    if setup_need is not None:
        out["setup_complete"] = v.setup_complete(
            [r for r in setup_need if v.combined.get(r, 0) < REAL]
        )
    return out


SETTLE_RES = ("WOOD", "BRICK", "SHEEP", "WHEAT")


def _trinity(c: dict[str, int]) -> float:
    """1 when wood+brick+wheat are all real — build roads and settle from pick 1."""
    return 1.0 if all(c.get(r, 0) >= REAL for r in ("WOOD", "BRICK", "WHEAT")) else 0.0


def _holds_lowest(v: CornerView, c: dict[str, int]) -> float:
    """Credit for locking board-lowest resource(s). Full credit when locking two+ lowests."""
    hits = [r for r in v.b.lowest if c.get(r, 0) >= REAL]
    if not hits:
        return 0.5 if any(c.get(r, 0) >= 2 for r in v.b.lowest) else 0.0
    if len(hits) >= 2:
        return 1.0
    return 1.0 if "WOOD" in hits else 0.85


def _build_kit(v: CornerView, c: dict[str, int]) -> float:
    """Fraction of the four settlement resources covered by corner + best #2 (road or setup)."""
    held = {r: c.get(r, 0) for r in SETTLE_RES}
    for second in (v.best_second(), v.best_setup_second()):
        if second is None:
            continue
        for r, d in v.b.res(second).items():
            if r in held:
                held[r] = max(held[r], d)
    return sum(1 for r in SETTLE_RES if held[r] >= REAL) / 4


def _wheat_flood(b: Board) -> float:
    """Wheat is abundant → expansion plans matter more than another wheat engine."""
    avg = sum(b.supply.values()) / len(b.supply)
    w = b.supply.get("WHEAT", 0)
    if w >= 1.3 * avg:
        return 1.0
    if w >= 1.15 * avg:
        return 0.6
    return 0.0


def _ows(v: CornerView) -> tuple[dict, str] | None:
    c = v.combined
    ore, wheat, sheep = c.get("ORE", 0), c.get("WHEAT", 0), c.get("SHEEP", 0)
    # Cities start with ore. Need ore plus wheat or sheep (wheat+sheep alone is not ows).
    if ore < REAL or (wheat < REAL and sheep < REAL):
        return None
    held = [r for r, n in (("ORE", ore), ("WHEAT", wheat), ("SHEEP", sheep)) if n >= REAL]
    missing = [r for r in ("ORE", "WHEAT", "SHEEP") if c.get(r, 0) < REAL]
    # Road follow-up *or* setup-style #2 elsewhere (logs: dual-ore often pairs with sheep on free #2).
    follow = (
        sum(v.path_or_setup(r) for r in missing) / len(missing) if missing else 1.0
    )
    ore_hexes = sum(
        1
        for t in v.b.map_.adjacent_tiles.get(v.node, [])
        if t.resource is not None and str(t.resource) == "ORE"
    )
    # Ore uses /8 so double-ore counts. Soft ore only when wheat is missing *and* setup/road
    # cannot cover it — dual-ore+sheep with a wheat #2 is a real plan.
    ore_feat = _clip(ore / 8)
    if wheat < REAL and v.path_or_setup("WHEAT") < 0.5:
        ore_feat *= 0.55
    # Held production in its slot; if missing, soft-credit a real road/setup #2 path
    # (sheep-first and wheat-first ows stay symmetric — path food/wool is not a zero).
    wheat_feat = (
        _clip(wheat / 5) if wheat >= REAL else 0.55 * v.path_or_setup("WHEAT")
    )
    feats = {
        "followup": follow,
        "dots": v.dots / v.b.max_dots,
        "ore": ore_feat,
        "wheat": wheat_feat,
    }
    if sheep >= REAL:
        feats["sheep"] = _clip(sheep / 5)
    else:
        sheep_path = v.path_or_setup("SHEEP")
        if sheep_path > 0:
            feats["sheep"] = 0.55 * sheep_path
    # City pair is symmetric in the third resource: ore+wheat with sheep path, or
    # ore+sheep with wheat path (road or setup #2). Dual-ore may also bank on wheat #2.
    if wheat >= REAL and sheep >= REAL:
        feats["city_pair"] = 1.0
    elif wheat >= REAL:
        if (
            v.path_or_setup("SHEEP") >= 0.5
            or ore_hexes >= 2
            or ore >= 8
        ):
            feats["city_pair"] = 1.0
        else:
            feats["city_pair"] = 0.35
    elif sheep >= REAL:
        if (
            v.path_or_setup("WHEAT") >= 0.5
            or ore_hexes >= 2
            or ore >= 8
        ):
            feats["city_pair"] = 1.0
        else:
            feats["city_pair"] = 0.35
    elif ore_hexes >= 2 and v.path_or_setup("WHEAT") >= 1.0:
        feats["city_pair"] = 0.75
    # This opening road expands into the missing ows piece (not merely setup #2 elsewhere).
    if missing:
        feats["road_covers_missing"] = sum(v.road_covers(r) for r in missing) / len(missing)
    else:
        feats["road_covers_missing"] = 1.0
    # Road helper when really held (scrap wood alone is not the plan).
    wood = c.get("WOOD", 0)
    if wood >= REAL:
        feats["wood"] = _clip(wood / 5)
    # Lock contested lowest resource(s) — e.g. ore+brick both lowest beats a thinner ore+wheat wing.
    feats["holds_lowest"] = _holds_lowest(v, c)
    note = f"holds {', '.join(held)}" + (f"; missing {', '.join(missing)}" if missing else "")
    if missing and v.setup_complete(missing) >= 1.0:
        note += f"; setup #2 covers {', '.join(missing)}"
    if missing and feats.get("road_covers_missing", 0) >= 0.5:
        covered = [r for r in missing if v.road_covers(r) >= 0.5]
        if covered:
            note += f"; road covers {', '.join(covered)}"
    if wood >= REAL:
        note += "; wood tempo"
    low_hits = [r for r in v.b.lowest if c.get(r, 0) >= REAL]
    if len(low_hits) >= 2:
        note += f"; locks lowest {', '.join(low_hits)}"
    elif low_hits:
        note += f"; holds lowest {low_hits[0]}"
    return _with_second(v, feats, setup_need=["ORE", "WHEAT", "SHEEP"]), note


def _city(v: CornerView) -> tuple[dict, str] | None:
    """Heavy ore + brick or wheat: city upgrades without needing full ows (e.g. double ore + brick)."""
    c = v.combined
    ore = c.get("ORE", 0)
    brick, wheat = c.get("BRICK", 0), c.get("WHEAT", 0)
    if ore < CITY_ORE_MIN:
        return None
    if brick < REAL and wheat < REAL:
        return None
    ore_hexes = sum(
        1
        for t in v.b.map_.adjacent_tiles.get(v.node, [])
        if t.resource is not None and str(t.resource) == "ORE"
    )
    # Dual ore + wheat is the classic city opener — lift slightly vs brick-only dual.
    if ore_hexes >= 2 and wheat >= REAL:
        dual = 0.95
    elif ore_hexes >= 2:
        dual = 0.85
    else:
        dual = 0.4
    feats = {
        "ore": _clip(ore / 8),
        "dual": dual,
        "dots": v.dots / v.b.max_dots,
    }
    if brick >= REAL:
        feats["brick"] = _clip(brick / 5)
    # Always score wheat (0 if brick-only) so brick-path cities dilute slightly vs ore+wheat.
    feats["wheat"] = _clip(wheat / 5) if wheat >= REAL else 0.0
    # Sheep on corner, down the road, or on setup-style #2.
    sheep_f = v.path_or_setup("SHEEP") if c.get("SHEEP", 0) < REAL else 1.0
    if c.get("SHEEP", 0) >= REAL:
        feats["sheep"] = _clip(c.get("SHEEP", 0) / 5)
    elif sheep_f > 0:
        feats["sheep_followup"] = sheep_f
    bits = [f"{ore} ore dots"]
    if ore_hexes >= 2:
        bits.append("two ore hexes")
    if brick >= REAL:
        bits.append(f"{brick} brick")
    if wheat >= REAL:
        bits.append(f"{wheat} wheat")
    note = "; ".join(bits)
    return _with_second(v, feats, setup_need=["SHEEP", "BRICK", "WOOD"]), note


def _wheat_engine(v: CornerView) -> tuple[dict, str] | None:
    """Heavy wheat opening (cities / devs) when ows does not apply — e.g. double wheat + wood."""
    c = v.combined
    wheat = c.get("WHEAT", 0)
    if wheat < WHEAT_ENGINE_MIN:
        return None
    wood = c.get("WOOD", 0)
    wheat_hexes = sum(
        1
        for t in v.b.map_.adjacent_tiles.get(v.node, [])
        if t.resource is not None and str(t.resource) == "WHEAT"
    )
    # Ore/sheep via corner, down this road, *or* assumed setup #2 (same idea as path_or_setup).
    ore_path = v.path_or_setup("ORE")
    sheep_path = v.path_or_setup("SHEEP")
    city_follow = (ore_path + sheep_path) / 2
    dual_wheat = wheat_hexes >= 2
    # Dual wheat + wood is a real engine (roads / VP / port) even before ore/sheep #2.
    wood_backed = dual_wheat and wood >= REAL
    if city_follow < 0.5 and not wood_backed:
        return None
    # Bare dual-wheat with no wood still needs a strong city path.
    if wood < REAL and city_follow < 0.75:
        return None
    dual = 1.0 if dual_wheat else 0.4
    # Soften dual when there is no wood — dual wheat alone often sims poorly.
    if dual_wheat and wood < REAL:
        dual = 0.55
    # Soft city_follow score when wood carries the plan (eligibility already allowed).
    if city_follow < 0.5 and wood_backed:
        city_follow = 0.35
    # Wood helper (city food) vs wood tempo (roads / extra settlements). Same pip source,
    # different story: sims show dual-wheat+wood wins on longest-road and board presence,
    # not only city follow-up.
    wood_amt = _clip(wood / 5)
    if wood >= REAL:
        # Real wood → road fuel; brick on corner or assumed #2 completes the road pair.
        if c.get("BRICK", 0) >= REAL or v.path_or_setup("BRICK") >= 0.5:
            wood_tempo = 1.0
        else:
            wood_tempo = 0.85
    else:
        wood_tempo = 0.0
    # Always include wood (0 if missing) so bare dual-wheat cannot grade ~70.
    feats = {
        "wheat": _clip(wheat / 8),
        "dual": dual,
        "wood": wood_amt,
        "wood_tempo": wood_tempo,
        "city_followup": city_follow,
        "dots": v.dots / v.b.max_dots,
    }
    bits = [f"{wheat} wheat dots"]
    if dual_wheat:
        bits.append("two wheat hexes")
    if c.get("ORE", 0) >= REAL:
        bits.append(f"{c.get('ORE', 0)} ore")
    if wood >= REAL:
        bits.append("wood helper" if wood_tempo < 1.0 else "wood tempo")
    if city_follow < 0.5 and wood_backed:
        bits.append("city path soft (wood-backed)")
    note = "; ".join(bits)
    return feats, note


def _army(v: CornerView) -> tuple[dict, str] | None:
    """Heavy sheep + wheat: knights / largest army (not a city plan, not settlement-brick)."""
    c = v.combined
    sheep, wheat = c.get("SHEEP", 0), c.get("WHEAT", 0)
    if wheat < REAL or sheep < REAL:
        return None
    # Full army pile, or a soft seed: real sheep+wheat with wood tempo and/or ore path
    # (upgrade sheep on road/setup #2 — same availability model as other strategies).
    sheep_soft = False
    if sheep < ARMY_SHEEP_MIN:
        if c.get("WOOD", 0) < REAL and v.path_or_setup("ORE") < 0.5:
            return None
        # Prefer seeds that can still grow sheep (road or setup #2 has a stronger sheep corner).
        if not any(
            v.b.res(n).get("SHEEP", 0) >= ARMY_SHEEP_MIN
            for n in (*v.good_available, *v.setup_available())
        ):
            return None
        sheep_soft = True
    sheep_hexes = sum(
        1
        for t in v.b.map_.adjacent_tiles.get(v.node, [])
        if t.resource is not None and str(t.resource) == "SHEEP"
    )
    ore_follow = v.path_or_setup("ORE")
    dual = 1.0 if sheep_hexes >= 2 else 0.4
    # Dual sheep without an ore path is a one-trick army — soft dual so it cannot shout ~80.
    if sheep_hexes >= 2 and ore_follow < 0.5:
        dual = 0.55
    if sheep_soft:
        dual = min(dual, 0.4)
    feats = {
        "sheep": _clip(sheep / 8),
        "dual": dual,
        "wheat": _clip(wheat / 5),
        # Always include (0 if missing) so no-ore army plans dilute.
        "ore_followup": ore_follow,
        "dots": v.dots / v.b.max_dots,
    }
    bits = [f"{sheep} sheep dots", f"{wheat} wheat"]
    if sheep_hexes >= 2:
        bits.append("two sheep hexes")
    if sheep_soft:
        bits.append("sheep soft (grows via #2)")
    note = "; ".join(bits)
    return _with_second(v, feats, setup_need=["ORE", "WOOD", "BRICK"]), note


def _settlement(v: CornerView) -> tuple[dict, str] | None:
    """Brick + wheat settlement engine (not dual-wheat city food — that stays wheat_engine)."""
    c = v.combined
    brick, wheat = c.get("BRICK", 0), c.get("WHEAT", 0)
    if brick < REAL or wheat < REAL:
        return None
    wheat_hexes = sum(
        1
        for t in v.b.map_.adjacent_tiles.get(v.node, [])
        if t.resource is not None and str(t.resource) == "WHEAT"
    )
    sheep, wood = c.get("SHEEP", 0), c.get("WOOD", 0)
    # Pure dual-wheat + brick with no sheep/wood is a wheat_engine shape, not this plan.
    if wheat_hexes >= 2 and sheep < REAL and wood < REAL:
        return None
    parts = sum(1 for r in SETTLE_RES if c.get(r, 0) >= REAL)
    # Builder third: sheep/wood on corner, or assumed on road/setup #2 (logs: expand path via #2).
    if sheep >= REAL or wood >= REAL:
        builder = 1.0
    elif v.path_or_setup("WOOD") >= 0.5 or v.path_or_setup("SHEEP") >= 0.5:
        builder = 0.85
    elif wood >= 2 or sheep >= 2:
        builder = 0.7
    elif wood > 0 or sheep > 0:
        builder = 0.45
    else:
        builder = 0.25
    trinity = _trinity(c)
    build_kit = _build_kit(v, c)
    # Wood is enough as the builder third — do not also zero-punish missing sheep when wood is real.
    feats = {
        "brick": _clip(brick / 5),
        "wheat": _clip(wheat / 8),
        "strong_wheat": 1.0 if wheat >= 5 else 0.4,
        "parts": parts / 4,
        "builder": builder,
        "wood": _clip(wood / 5),
        "trinity": trinity,
        "holds_lowest": _holds_lowest(v, c),
        "build_kit": build_kit,
        "wheat_flood": _wheat_flood(v.b),
        "dots": v.dots / v.b.max_dots,
    }
    if sheep >= REAL or wood < REAL:
        feats["sheep"] = _clip(sheep / 5)
    bits = [f"{brick} brick", f"{wheat} wheat", f"{parts}/4 settlement resources"]
    if trinity:
        bits.append("wood+brick+wheat ready")
    if builder >= 0.85 and wood < REAL and sheep < REAL:
        bits.append("builder via #2")
    if build_kit >= 1.0:
        bits.append("full build kit after #2")
    note = "; ".join(bits)
    return _with_second(v, feats, setup_need=list(SETTLE_RES)), note


def _wood_brick(v: CornerView) -> tuple[dict, str] | None:
    c = v.combined
    wood, brick = c.get("WOOD", 0), c.get("BRICK", 0)
    wood_here, brick_here = wood >= REAL, brick >= REAL
    via = ""
    if not wood_here or not brick_here:
        need = "BRICK" if wood_here else "WOOD" if brick_here else None
        if need is None:
            return None
        down = [n for n in v.good_available if v.b.res(n).get(need, 0) >= REAL]
        if not down:
            return None
        got = max(v.b.res(n)[need] for n in down)
        # Road+settlement for the missing half is a weak plan vs both on the corner.
        if need == "BRICK":
            brick = 0.25 * got
        else:
            wood = 0.25 * got
        via = f"; {need} down the road at node {down[0]}"
    # Roads need food/wool to settle. Prefer it on the corner; else setup/road #2
    # when both wood and brick are already on the spot (logs: brick-road expand).
    food = c.get("WHEAT", 0) + c.get("SHEEP", 0)
    food_on_corner = food >= REAL
    food_via = ""
    if not food_on_corner:
        if not (wood_here and brick_here):
            return None
        # Full coverage only (1.0) — soft 0.5 "food somewhere" was promoting weak champs.
        via_food = max(v.path_or_setup("WHEAT"), v.path_or_setup("SHEEP"))
        if via_food < 1.0:
            return None
        food = REAL  # soft stand-in for scoring
        food_via = "; food via #2"
    on_corner = 1.0 if (wood_here and brick_here) else 0.2
    # Food on a road-half plan is weaker than food with both wood+brick on the spot.
    # Planned food (not on corner) is softer still — like settlement builder-via-#2.
    wheat_sheep = _clip(food / 5) * (1.0 if on_corner == 1.0 else 0.6)
    if not food_on_corner:
        wheat_sheep *= 0.85
    trinity = _trinity(c)
    build_kit = _build_kit(v, c)
    feats = {
        "wood": _clip(wood / 5),
        "brick": _clip(brick / 5),
        "on_corner": on_corner,
        "room": min(len(v.good_available), 2) / 2,
        "wheat_sheep": wheat_sheep,
        "trinity": trinity,
        "holds_lowest": _holds_lowest(v, c),
        "build_kit": build_kit,
        "wheat_flood": _wheat_flood(v.b),
        "dots": v.dots / v.b.max_dots,
    }
    note = f"{len(v.good_available)} good corner(s) assumed available down the road{via}{food_via}"
    if trinity:
        note += "; wood+brick+wheat ready"
    return _with_second(v, feats, setup_need=list(SETTLE_RES)), note


def _scarce(v: CornerView) -> tuple[dict, str] | None:
    """Only true scarce resources (≤75% of average supply), not merely the lowest."""
    if not v.b.scarce:
        return None
    best = None
    average = sum(v.b.supply.values()) / len(v.b.supply)
    for r in v.b.scarce:
        have = v.own.get(r, 0)
        if have < REAL:
            continue
        strong = [n for n in v.b.legal if v.b.res(n).get(r, 0) >= REAL]
        gone = {v.node, *STATIC_GRAPH.neighbors(v.node)}
        removed = sum(1 for n in strong if n in gone)
        # Wheat/ore on the corner = city follow-up. Sheep alone is not enough (brick+sheep
        # still sims as road spam). Setup #2 wheat/ore is only soft credit.
        own_city = max(v.own.get("WHEAT", 0), v.own.get("ORE", 0))
        if own_city >= REAL:
            second_plan = _clip(own_city / 5)
        elif any(
            max(v.b.res(n).get("WHEAT", 0), v.b.res(n).get("ORE", 0)) >= REAL
            for n in v.setup_available()
        ):
            second_plan = 0.3
        else:
            second_plan = 0.0
        # Opportunity cost: many strong corners still open ⇒ scarce is a weak first story
        # (seat 1 usually has a full field). High only when the board is already thin.
        rich = [n for n in v.b.legal if v.b.dots(n) >= GOOD_CORNER]
        left = sum(1 for n in rich if n not in gone)
        few_strong = _clip(1.0 - left / 8)  # 8+ left → ~0; 0 left → 1
        feats = {
            "share": _clip((have / v.b.supply[r]) / 0.5),
            "severity": _clip((average - v.b.supply[r]) / (0.4 * average)),
            "denial": removed / len(strong) if strong else 0.0,
            "second_plan": second_plan,
            "few_strong": few_strong,
            "dots": v.dots / v.b.max_dots,
        }
        note = f"{r}: {have} of {v.b.supply[r]} dots, removes {removed} of {len(strong)} {r} corners"
        if second_plan < 0.4:
            note += "; thin city/dev follow-up"
        if few_strong < 0.35:
            note += f"; {left} strong corners still open"
        if best is None or sum(feats.values()) > sum(best[0].values()):
            best = (feats, note)
    return best


def _port(v: CornerView) -> tuple[dict, str] | None:
    """Matching 2:1 port engine only — 3:1 is gravy on a production/city plan, not a port plan."""
    options = []
    if v.node in v.b.port_map:
        options.append((v.node, 1.0))
    for n in v.available:
        if n in v.b.port_map:
            options.append((n, 0.6))
    best = None
    for spot, near in options:
        port = v.b.port_map[spot]
        if port == "3:1":
            continue
        match = max(v.combined.get(port, 0), v.b.res(spot).get(port, 0) if spot != v.node else 0)
        # Need a real dump (6+ dots); thin 4–5 pip ports sim poorly as the plan.
        if match < 6:
            continue
        # Production beyond the port resource — pure dumps (dual wheat on wheat 2:1) sim poorly.
        helper = _clip(sum(d for r, d in v.combined.items() if r != port) / 6)
        # City-resource 2:1 ports convert better than wood/brick; scale by how much you match.
        city_match = _clip(match / 8) if port in ("ORE", "WHEAT", "SHEEP") else 0.25
        if spot != v.node:
            # Production + path to port often beats sitting on an empty port — lift when helper is real.
            near = 0.55 if helper >= 0.5 else 0.4
            city_match *= 0.7
        elif helper < 0.35:
            # On-corner pure match dump — do not max near/city_match.
            near = 0.45
            city_match *= 0.55
        feats = {
            "match": _clip(match / 8),
            "port_type": 1.0,
            "near": near,
            "city_match": city_match,
            "helper": helper,
            "dots": v.dots / v.b.max_dots,
        }
        where = "on the corner" if spot == v.node else f"at node {spot}, two roads away"
        note = f"{port} port {where}, {match} matching dots"
        if helper < 0.35:
            note += "; thin helper production"
        if best is None or sum(feats.values()) > sum(best[0].values()):
            best = (feats, note)
    return best


STRATEGIES = {
    "ows": _ows,
    "city": _city,
    "wheat_engine": _wheat_engine,
    "army": _army,
    "settlement": _settlement,
    "wood_brick": _wood_brick,
    "scarce": _scarce,
    "port": _port,
}


def _roads(b: Board, node: int) -> list[tuple[int, int]]:
    out = []
    for m in STATIC_GRAPH.neighbors(node):
        edge = tuple(sorted((node, m)))
        if edge not in b.roads_taken:
            out.append(edge)
    return out


def _grade(weights: dict[str, float], feats: dict[str, float]) -> float:
    total = sum(weights.get(k, 0) for k in feats)
    if total <= 0:
        return 0.0
    return round(100 * sum(weights.get(k, 0) * f for k, f in feats.items()) / total, 1)


def grade_board(game: Game, color, pick: int, legal: list[int], top: int = 6) -> dict:
    """Grades for every legal corner under every strategy, and each strategy's champion.

    Returns a JSON-ready report: per strategy the champion (node, road, grade, features, note)
    and the `top` best corners with their grades.
    """
    b = board_facts(game, color, pick, legal)
    weights = load_weights()
    report = {
        "supply": b.supply,
        "lowest": b.lowest,
        "scarce": b.scarce,
        "placements_before_next": b.placements_before_next,
        "strategies": {},
    }
    for name, fn in STRATEGIES.items():
        graded = []
        for node in legal:
            best = None
            for road in _roads(b, node):
                out = fn(CornerView(b, node, road))
                if out is None:
                    continue
                feats, note = out
                g = _grade(weights.get(name, {}), feats)
                if best is None or g > best["grade"]:
                    best = {
                        "node": node,
                        "road": list(road),
                        "grade": g,
                        "features": {k: round(v, 3) for k, v in feats.items()},
                        "note": note,
                    }
            if best is not None:
                graded.append(best)
        graded.sort(key=lambda x: (-x["grade"], -b.dots(x["node"]), x["node"]))
        report["strategies"][name] = {
            "label": LABELS[name],
            "champion": graded[0] if graded else None,
            "eligible": len(graded),
            "top": graded[:top],
            "grades": {str(x["node"]): x["grade"] for x in graded},
        }
    return report


def champions(report: dict) -> dict[str, int]:
    return {
        name: s["champion"]["node"]
        for name, s in report["strategies"].items()
        if s["champion"] is not None
    }


def master_fit(report: dict, node: int) -> dict:
    """Where the master's corner stands in every strategy: grade and rank, or not eligible."""
    out = {}
    for name, s in report["strategies"].items():
        grades = s["grades"]
        if str(node) not in grades:
            out[name] = {"eligible": False}
            continue
        g = grades[str(node)]
        rank = 1 + sum(1 for other in grades.values() if other > g)
        out[name] = {"eligible": True, "grade": g, "rank": rank, "of": len(grades)}
    return out
