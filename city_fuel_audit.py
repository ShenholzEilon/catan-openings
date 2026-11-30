"""Behavior audit: do bots save for cities when they already have ore+wheat feedstock?

Locks opens 1–7 from a calibrate jsonl row, places pick-8 settle+road, plays out games.
Reports cities/settlements and fuel-waste patterns (not win rate as the success gate).

Usage:
  .\\.venv\\Scripts\\python.exe city_fuel_audit.py
  .\\.venv\\Scripts\\python.exe city_fuel_audit.py --games 40 --out city_fuel_baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["PYTHONHASHSEED"] = "0"

from catanatron.models.enums import CITY, SETTLEMENT, ActionType
from catanatron.state_functions import player_key

from catan_openings.calibrate import normalize_opening
from catan_openings.human_board import (
    apply_human_settlement,
    game_with_seat_order,
    parse_port_placements,
    parse_seats,
    rebuild_map,
)
from catan_openings.master import _apply_forced_road, legal_settlements
from catan_openings.simulate import _finish_setup
from catan_openings.v89 import V89PortBuildPlayer, _hand_counts, _hand_size

RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
ORE_I, WHEAT_I = RES.index("ORE"), RES.index("WHEAT")
ENTRY_PATH = Path("calibrate_out.jsonl")
SEEDS_BASE = 424242

ENTRY = None
BASE = None
HUMAN_NODE = None
HUMAN_ROAD = None


def _load_entry(path: Path) -> dict:
    lines = path.read_text(encoding="utf-8").strip().splitlines()
    return json.loads(lines[-1])


def _build_base(entry: dict):
    seats = parse_seats(entry.get("seat_colors") or entry["seats"])
    map_ = rebuild_map(entry["tiles"], parse_port_placements(entry["ports"]))
    game = game_with_seat_order(map_, seats)
    opening = normalize_opening(entry["opening"])
    for op in opening[:7]:
        apply_human_settlement(game, op["settlement"], op["road"])
    return game, opening[7]["settlement"], tuple(sorted(opening[7]["road"]))


def _init(path_str: str):
    global ENTRY, BASE, HUMAN_NODE, HUMAN_ROAD
    ENTRY = _load_entry(Path(path_str))
    BASE, HUMAN_NODE, HUMAN_ROAD = _build_base(ENTRY)
    V89PortBuildPlayer.city_overrides = 0


def _touches(state, color, resource: str) -> bool:
    nodes = list(state.buildings_by_color[color][SETTLEMENT]) + list(
        state.buildings_by_color[color][CITY]
    )
    for node in nodes:
        for t in state.board.map.adjacent_tiles.get(node, []):
            if t.resource is not None and str(t.resource) == resource:
                return True
    return False


def _feedstock(state, color) -> bool:
    return _touches(state, color, "ORE") and _touches(state, color, "WHEAT")


def _city_shortfall(state, color) -> int:
    hand = _hand_counts(state, color)
    return max(0, 3 - hand[ORE_I]) + max(0, 2 - hand[WHEAT_I])


def _maritime_gives(action) -> list[str]:
    return [str(r) for r in action.value[:4] if r is not None]


def _play_one(args):
    seed, path_str = args
    if BASE is None:
        _init(path_str)
    g = BASE.copy()
    color = g.state.current_color()
    node = HUMAN_NODE
    if node not in legal_settlements(g):
        return {"illegal": True}

    settle = next(
        a
        for a in g.playable_actions
        if a.action_type == ActionType.BUILD_SETTLEMENT and a.value == node
    )
    g.execute(settle)
    _apply_forced_road(g, node, HUMAN_ROAD)
    _finish_setup(g, color, seed)
    V89PortBuildPlayer.city_overrides = 0
    V89PortBuildPlayer.city_fuel_guards = 0

    city_legal_skipped = 0
    near_miss_sprawl = 0
    fuel_maritime = 0
    fuel_offer_give = 0
    settle_while_short = 0
    our_decisions = 0

    while g.winning_color() is None and g.state.num_turns < 1000:
        cur = g.state.current_color()
        acts = g.playable_actions
        if cur != color:
            g.play_tick()
            continue

        our_decisions += 1
        hand = _hand_counts(g.state, color)
        cities_now = len(g.state.buildings_by_color[color][CITY])
        feed = _feedstock(g.state, color)
        short = _city_shortfall(g.state, color)
        city_legal = any(a.action_type == ActionType.BUILD_CITY for a in acts)
        action = g.state.current_player().decide(g, acts)

        if city_legal and action.action_type != ActionType.BUILD_CITY:
            city_legal_skipped += 1

        if (
            feed
            and cities_now == 0
            and short == 1
            and action.action_type in (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_ROAD)
        ):
            near_miss_sprawl += 1

        if feed and cities_now == 0 and short > 0:
            if action.action_type == ActionType.BUILD_SETTLEMENT:
                settle_while_short += 1
            if action.action_type == ActionType.MARITIME_TRADE:
                gives = _maritime_gives(action)
                if "ORE" in gives or "WHEAT" in gives:
                    # Spending city fuel while still short of first city.
                    if (hand[ORE_I] < 3 and "ORE" in gives) or (
                        hand[WHEAT_I] < 2 and "WHEAT" in gives
                    ):
                        fuel_maritime += 1
            if action.action_type == ActionType.OFFER_TRADE:
                # offer value: 5 give + 5 ask
                gives = action.value[0:5]
                if (hand[ORE_I] < 3 and gives[ORE_I] > 0) or (
                    hand[WHEAT_I] < 2 and gives[WHEAT_I] > 0
                ):
                    fuel_offer_give += 1

        g.execute(action)

    winner = g.winning_color()
    pkey = player_key(g.state, color)
    ps = g.state.player_state
    buildings = sorted(
        list(g.state.buildings_by_color[color][CITY])
        + list(g.state.buildings_by_color[color][SETTLEMENT])
    )
    return {
        "illegal": False,
        "won": winner == color,
        "vp": int(ps[f"{pkey}_ACTUAL_VICTORY_POINTS"]),
        "cities": len(g.state.buildings_by_color[color][CITY]),
        "settlements": len(g.state.buildings_by_color[color][SETTLEMENT]),
        "buildings": buildings,
        "city_legal_skipped": city_legal_skipped,
        "near_miss_sprawl": near_miss_sprawl,
        "fuel_maritime": fuel_maritime,
        "fuel_offer_give": fuel_offer_give,
        "settle_while_short": settle_while_short,
        "our_decisions": our_decisions,
        "city_overrides": int(V89PortBuildPlayer.city_overrides),
        "city_fuel_guards": int(getattr(V89PortBuildPlayer, "city_fuel_guards", 0)),
    }


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("illegal")]
    n = len(ok) or 1
    hits = Counter()
    for r in ok:
        for b in r["buildings"]:
            hits[b] += 1

    def avg(key):
        return sum(r[key] for r in ok) / n

    return {
        "n": len(ok),
        "win": avg("won"),
        "vp": avg("vp"),
        "cities": avg("cities"),
        "settlements": avg("settlements"),
        "city_legal_skipped": avg("city_legal_skipped"),
        "near_miss_sprawl": avg("near_miss_sprawl"),
        "fuel_maritime": avg("fuel_maritime"),
        "fuel_offer_give": avg("fuel_offer_give"),
        "settle_while_short": avg("settle_while_short"),
        "city_overrides": avg("city_overrides"),
        "city_fuel_guards": avg("city_fuel_guards"),
        "top_buildings": hits.most_common(8),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--entry", type=Path, default=ENTRY_PATH)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--label", default="audit")
    args = p.parse_args(argv)

    _init(str(args.entry))
    print(f"label={args.label} node={HUMAN_NODE} road={HUMAN_ROAD} games={args.games}")
    seeds = [SEEDS_BASE + i for i in range(args.games)]
    tasks = [(s, str(args.entry)) for s in seeds]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(str(args.entry),)) as pool:
        rows = list(pool.map(_play_one, tasks))
    summary = summarize(rows)
    summary["label"] = args.label
    summary["node"] = HUMAN_NODE
    summary["road"] = list(HUMAN_ROAD)
    print(json.dumps({k: v for k, v in summary.items() if k != "top_buildings"}, indent=2))
    print("top_buildings", summary["top_buildings"])
    if args.out:
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
