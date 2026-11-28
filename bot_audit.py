"""How do the simulation bots actually play? Replays games from a logged first pick and counts.

Usage:
    .\\.venv\\Scripts\\python.exe bot_audit.py              # last logged pick, 60 games
    .\\.venv\\Scripts\\python.exe bot_audit.py --games 120 --line -2
    .\\.venv\\Scripts\\python.exe bot_audit.py --port-build # force 2:1/3:1 when it unlocks a build
    .\\.venv\\Scripts\\python.exe bot_audit.py --trade low  # dial down domestic offer search

The board, seat order and the master's settlement + road come from trainer_history.jsonl. The
rest of the setup and the game are played exactly like the trainer's simulation (same bots, same
setup noise). Only a pick-1 entry can be replayed (later picks need the earlier placements).
See STRATEGIES.md, section "Can we trust the bots?".
"""

from __future__ import annotations

import argparse
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

os.environ["PYTHONHASHSEED"] = "0"

from catanatron.game import TURNS_LIMIT  # noqa: E402
from catanatron.models.enums import CITY, SETTLEMENT, ActionType  # noqa: E402
from catanatron.state_functions import player_key  # noqa: E402

from _investigate import load_entry, rebuild_map  # noqa: E402
from catan_openings.master import apply_pick  # noqa: E402
from catan_openings.simulate import _finish_setup, new_game  # noqa: E402

RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
BASE = None  # set in workers


def _base_game(entry):
    map_ = rebuild_map(entry)
    want = [s.split("(")[1].rstrip(")") for s in entry["seats"]]
    for seed in range(5000):
        g = new_game(map_, seed=seed)
        if [c.value for c in g.state.colors] == want:
            return g
    raise RuntimeError("could not reproduce the seat order")


def _apply_trade_mode(mode: str) -> None:
    """Dial domestic offer search (module globals read each decide())."""
    import catan_openings.v89 as v89

    if mode == "off":
        # No offer children in search — bank/port compete without haggling.
        v89.TRADE_K = 0
        v89.OFFER_TOP = 0
        v89.OFFER_ANY = 0
        v89.OFFER_CAP = 0
    elif mode == "low":
        # Softer than default vnets3w40c2x (k=3, top=40, cap=2).
        v89.TRADE_K = 1
        v89.OFFER_TOP = 10
        v89.OFFER_ANY = 0
        v89.OFFER_CAP = 1
    else:
        # Default trainer: vnets3w40c2x
        v89.TRADE_K = 3
        v89.OFFER_TOP = 40
        v89.OFFER_ANY = 0
        v89.OFFER_CAP = 2


def _init(line, trade_mode="c2", port_build=False):
    global BASE
    import catan_openings.simulate as sim
    from catan_openings.v89 import V89Player, V89PortBuildPlayer

    # Trainer default is V89PortBuildPlayer; --port-build forces it, else leave simulate default
    # unless comparing plain v89w (pass port_build=False after resetting is not enough — use flag).
    if port_build:
        sim.PLAYER_CLS = V89PortBuildPlayer
    V89PortBuildPlayer.forced_trades = 0
    V89PortBuildPlayer.forced_by_rate = {2: 0, 3: 0}
    V89PortBuildPlayer.embargo_rejects = 0
    V89PortBuildPlayer.bank_to_port = 0
    V89PortBuildPlayer.blocked_4to1 = 0
    V89PortBuildPlayer.suppressed_offers = 0
    V89PortBuildPlayer.friendly_accepts = 0
    V89PortBuildPlayer.friendly_confirms = 0
    _apply_trade_mode(trade_mode)
    entry = load_entry(line)
    BASE = _base_game(entry)
    m = entry["result"]["master"]
    apply_pick(BASE, m["node"], tuple(m["road"]))


def _hand(state, color) -> int:
    k = player_key(state, color)
    return sum(state.player_state[f"{k}_{r}_IN_HAND"] for r in RES)


def _public_vp(state, color) -> int:
    return state.player_state[f"{player_key(state, color)}_VICTORY_POINTS"]


def _play(seed: int) -> dict:
    g = BASE.copy()
    me = g.state.colors[0]
    rng = random.Random(seed)
    g.random = rng
    g.state.random = rng
    deck = g.state.development_listdeck
    g.state.development_listdeck = rng.sample(deck, len(deck))
    setup, _road = _finish_setup(g, me, seed)
    per = defaultdict(Counter)
    first_city = {}
    first_new_settlement = {}
    sevens = 0
    while g.winning_color() is None and g.state.num_turns < TURNS_LIMIT:
        rec = g.play_tick()
        a = rec.action
        c = a.color
        t = a.action_type
        if t == ActionType.ROLL and sum(a.value) == 7:
            sevens += 1
        elif t == ActionType.MARITIME_TRADE:
            given = sum(1 for x in a.value[:4] if x is not None)
            per[c][f"trade_{given}to1"] += 1
        elif t == ActionType.OFFER_TRADE:
            per[c]["domestic_offers"] += 1
        elif t == ActionType.ACCEPT_TRADE:
            per[c]["domestic_accepts"] += 1
        elif t == ActionType.CONFIRM_TRADE:
            # One completed deal: credit both offeror and accepting partner.
            per[c]["domestic_completed"] += 1
            partner = a.value[10]
            per[partner]["domestic_completed"] += 1
        elif t == ActionType.REJECT_TRADE:
            per[c]["domestic_rejects"] += 1
        elif t == ActionType.BUY_DEVELOPMENT_CARD:
            per[c]["dev_bought"] += 1
        elif t == ActionType.PLAY_KNIGHT_CARD:
            per[c]["knight"] += 1
        elif t == ActionType.PLAY_MONOPOLY:
            per[c]["monopoly"] += 1
        elif t == ActionType.PLAY_YEAR_OF_PLENTY:
            per[c]["year_of_plenty"] += 1
        elif t == ActionType.PLAY_ROAD_BUILDING:
            per[c]["road_building"] += 1
        elif t == ActionType.DISCARD_RESOURCE:
            per[c]["discarded_cards"] += 1
        elif t == ActionType.BUILD_SETTLEMENT:
            per[c]["settlements_built"] += 1
            first_new_settlement.setdefault(c, g.state.num_turns)
        elif t == ActionType.BUILD_CITY:
            per[c]["cities_built"] += 1
            first_city.setdefault(c, g.state.num_turns)
        elif t == ActionType.BUILD_ROAD:
            per[c]["roads_built"] += 1
        elif t == ActionType.MOVE_ROBBER:
            coord, victim = a.value
            per[c]["robber_moves"] += 1
            tile = g.state.board.map.land_tiles[coord]
            on_tile = {
                g.state.board.buildings[n][0]
                for n in tile.nodes.values()
                if n in g.state.board.buildings
            }
            others = [x for x in g.state.colors if x != c]
            top = max(_public_vp(g.state, x) for x in others)
            leaders = {x for x in others if _public_vp(g.state, x) == top}
            if on_tile & leaders:
                per[c]["robber_on_leader"] += 1
            if c in on_tile:
                per[c]["robber_on_self"] += 1
            if tile.number in (6, 8):
                per[c]["robber_on_6_8"] += 1
            if victim is None:
                per[c]["robber_no_steal"] += 1
        elif t == ActionType.END_TURN:
            h = _hand(g.state, c)
            per[c]["end_turns"] += 1
            per[c]["end_hand_total"] += h
            if h > 7:
                per[c]["end_hand_over_7"] += 1
    winner = g.winning_color()
    out = {
        "seed": seed,
        "turns": g.state.num_turns,
        "winner": winner.value if winner else None,
        "me": me.value,
        "sevens": sevens,
        "setup": setup,
        "players": {},
    }
    for c in g.state.colors:
        k = player_key(g.state, c)
        ps = g.state.player_state
        out["players"][c.value] = {
            **per[c],
            "vp": ps[f"{k}_ACTUAL_VICTORY_POINTS"],
            "settlements": len(g.state.buildings_by_color[c][SETTLEMENT]),
            "cities": len(g.state.buildings_by_color[c][CITY]),
            "vp_cards": ps[f"{k}_VICTORY_POINT_IN_HAND"],
            "longest_road": int(ps[f"{k}_HAS_ROAD"]),
            "largest_army": int(ps[f"{k}_HAS_ARMY"]),
            "first_city_turn": first_city.get(c),
            "first_new_settlement_turn": first_new_settlement.get(c),
        }
    return out


def _avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=60)
    parser.add_argument("--line", type=int, default=-1)
    parser.add_argument(
        "--trade",
        choices=("c2", "low", "off"),
        default="c2",
        help="domestic offer search: c2=trainer default, low=k1/top10/cap1, off=no offer search",
    )
    parser.add_argument(
        "--port-build",
        action="store_true",
        help="force V89PortBuildPlayer (also the trainer default): human-ish ports + domestic",
    )
    args = parser.parse_args()
    entry = load_entry(args.line)
    if entry["pick"] != 1:
        raise SystemExit("bot_audit replays pick-1 entries only")
    m = entry["result"]["master"]
    print(f"{entry['time']}  seats {entry['seats']}  master node {m['node']} road {m['road']}", flush=True)
    print(f"trade mode: {args.trade}", flush=True)
    print(f"port_build: {args.port_build}", flush=True)

    workers = max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init,
        initargs=(args.line, args.trade, args.port_build),
    ) as pool:
        games = list(pool.map(_play, range(args.games), chunksize=2))

    n = len(games)
    me = games[0]["me"]
    finished = [x for x in games if x["winner"]]
    print(f"\n{n} games, {len(finished)} finished before the turn limit, avg {(_avg([x['turns'] for x in games])):.0f} turns "
          f"(a turn is one player's turn, so about {_avg([x['turns'] for x in games]) / 4:.0f} rounds)")
    print("winners:", dict(Counter(x["winner"] for x in games)), f"(the picking seat is {me})")
    print(f"sevens per game {_avg([x['sevens'] for x in games]):.1f}")

    print("\n-- how the winner got 10 points (average) --")
    src = Counter()
    for x in finished:
        p = x["players"][x["winner"]]
        src["settlements"] += p["settlements"]
        src["cities x2"] += 2 * p["cities"]
        src["VP cards"] += p["vp_cards"]
        src["longest road 2"] += 2 * p["longest_road"]
        src["largest army 2"] += 2 * p["largest_army"]
    for k, v in src.items():
        print(f"  {k:15} {v / max(1, len(finished)):.1f}")

    print("\n-- per player per game (average over all four seats) --")
    keys = [
        "settlements_built", "cities_built", "roads_built", "dev_bought", "knight", "monopoly",
        "year_of_plenty", "road_building", "trade_4to1", "trade_3to1", "trade_2to1",
        "domestic_completed", "domestic_offers", "domestic_accepts", "domestic_rejects",
        "robber_moves", "robber_on_leader", "robber_on_self", "robber_on_6_8", "robber_no_steal",
        "discarded_cards", "end_hand_over_7",
    ]
    rows = [p for x in games for p in x["players"].values()]
    for k in keys:
        print(f"  {k:18} {_avg([p.get(k, 0) for p in rows]):6.2f}")
    # Table-wide completed deals = confirms/game (each confirm counted once).
    confirms = _avg([
        sum(p.get("domestic_completed", 0) for p in x["players"].values()) / 2
        for x in games
    ])
    print(f"  {'completed deals/game (table)':18} {confirms:6.2f}")
    print(f"  {'avg hand at end of turn':18} {sum(p.get('end_hand_total', 0) for p in rows) / max(1, sum(p.get('end_turns', 0) for p in rows)):6.2f}")
    print(f"  {'first city (turn)':18} {_avg([p['first_city_turn'] for p in rows]):6.1f}")
    print(f"  {'first new settlement (turn)':18} {_avg([p['first_new_settlement_turn'] for p in rows]):6.1f}")

    print("\n-- winners vs losers --")
    for label, pick in (("winners", lambda x, c: x["winner"] == c), ("losers", lambda x, c: x["winner"] and x["winner"] != c)):
        sel = [p for x in finished for c, p in x["players"].items() if pick(x, c)]
        print(f"  {label:8} cities {_avg([p['cities'] for p in sel]):.1f}  settlements {_avg([p['settlements'] for p in sel]):.1f}  "
              f"dev {_avg([p.get('dev_bought', 0) for p in sel]):.1f}  army {_avg([p['largest_army'] for p in sel]):.2f}  "
              f"road {_avg([p['longest_road'] for p in sel]):.2f}  2:1 trades {_avg([p.get('trade_2to1', 0) for p in sel]):.1f}")

    print("\n-- robber targeting --")
    moves = sum(p.get("robber_moves", 0) for p in rows)
    if moves:
        for k in ("robber_on_leader", "robber_on_self", "robber_on_6_8", "robber_no_steal"):
            print(f"  {k:18} {sum(p.get(k, 0) for p in rows) / moves:.0%} of robber moves")


if __name__ == "__main__":
    main()
