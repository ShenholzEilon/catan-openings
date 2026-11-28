"""Trust bar for the playout bot: trade hygiene + master-pick win rate on a logged board.

Usage:
    .\\.venv\\Scripts\\python.exe trust_bots.py              # last pick-1, 24 games
    .\\.venv\\Scripts\\python.exe trust_bots.py --games 40 --line -1
    .\\.venv\\Scripts\\python.exe trust_bots.py --compare-a99  # also run uncapped haggling (slow)

Prints offers/confirms/discards/robber, picking-seat win rate vs logged trainer result, and a
pass/fail checklist. Exit 1 if hygiene fails.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

os.environ["PYTHONHASHSEED"] = "0"

from catanatron.game import TURNS_LIMIT
from catanatron.models.enums import CITY, SETTLEMENT, ActionType
from catanatron.state_functions import player_key

from _investigate import load_entry
from bot_audit import _base_game
from catan_openings.master import apply_pick, game_after_settlement, node_tiles_text
from catan_openings.simulate import _finish_setup, new_game

RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
BASE = None
ME = None
MODE = "c2"  # set in workers


def _init(line: int, mode: str):
    global BASE, ME, MODE
    MODE = mode
    # Configure v89 knobs before players are constructed / decide runs.
    import catan_openings.v89 as v89

    if mode == "a99":
        v89.OFFER_ANY = 99
        v89.OFFER_CAP = 0
    else:
        v89.OFFER_ANY = 0
        v89.OFFER_CAP = 2
    v89._installed = False  # force re-install with spent_offers in this process

    entry = load_entry(line)
    BASE = _base_game(entry)
    m = entry["result"]["master"]
    apply_pick(BASE, m["node"], tuple(m["road"]))
    ME = BASE.state.colors[0]


def _play(seed: int) -> dict:
    import catan_openings.v89 as v89

    if MODE == "a99":
        v89.OFFER_ANY = 99
        v89.OFFER_CAP = 0
    else:
        v89.OFFER_ANY = 0
        v89.OFFER_CAP = 2

    g = BASE.copy()
    me = ME
    rng = random.Random(seed)
    g.random = rng
    g.state.random = rng
    deck = g.state.development_listdeck
    g.state.development_listdeck = rng.sample(deck, len(deck))
    setup, _road = _finish_setup(g, me, seed)

    offers = confirms = rejects = maritime = discards = 0
    max_spent = 0
    cities = settlements = knights = 0
    robber_leader = robber_moves = 0
    me_cities = 0
    me_devs = 0
    while g.winning_color() is None and g.state.num_turns < TURNS_LIMIT:
        max_spent = max(max_spent, len(getattr(g.state, "spent_offers", ())))
        rec = g.play_tick()
        a = rec.action
        t = a.action_type
        if t == ActionType.OFFER_TRADE:
            offers += 1
        elif t == ActionType.REJECT_TRADE:
            rejects += 1
        elif t == ActionType.CONFIRM_TRADE:
            confirms += 1
        elif t == ActionType.MARITIME_TRADE:
            maritime += 1
        elif t == ActionType.DISCARD_RESOURCE:
            discards += 1
        elif t == ActionType.BUILD_CITY:
            cities += 1
            if a.color == me:
                me_cities += 1
        elif t == ActionType.BUILD_SETTLEMENT:
            settlements += 1
        elif t == ActionType.PLAY_KNIGHT_CARD:
            knights += 1
        elif t == ActionType.BUY_DEVELOPMENT_CARD and a.color == me:
            me_devs += 1
        elif t == ActionType.MOVE_ROBBER:
            robber_moves += 1
            coord, _victim = a.value
            tile = g.state.board.map.land_tiles[coord]
            on = {
                g.state.board.buildings[n][0]
                for n in tile.nodes.values()
                if n in g.state.board.buildings
            }
            others = [x for x in g.state.colors if x != a.color]
            top = max(
                g.state.player_state[f"{player_key(g.state, x)}_VICTORY_POINTS"] for x in others
            )
            leaders = {
                x
                for x in others
                if g.state.player_state[f"{player_key(g.state, x)}_VICTORY_POINTS"] == top
            }
            robber_leader += bool(on & leaders)

    winner = g.winning_color()
    k = player_key(g.state, me)
    return {
        "seed": seed,
        "turns": g.state.num_turns,
        "winner": winner.value if winner else None,
        "me": me.value,
        "won": winner == me,
        "me_vp": g.state.player_state[f"{k}_ACTUAL_VICTORY_POINTS"],
        "me_cities": me_cities,
        "me_devs": me_devs,
        "offers": offers,
        "confirms": confirms,
        "rejects": rejects,
        "maritime": maritime,
        "discards": discards,
        "cities": cities,
        "settlements": settlements,
        "knights": knights,
        "robber_moves": robber_moves,
        "robber_leader": robber_leader,
        "max_spent": max_spent,
        "setup": setup,
    }


def _avg(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def run_mode(line: int, games: int, mode: str, workers: int) -> list[dict]:
    print(f"\n=== mode {mode}  games={games}  workers={workers} ===", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(line, mode)) as pool:
        futs = [pool.submit(_play, s) for s in range(games)]
        out = []
        for i, fut in enumerate(as_completed(futs), 1):
            out.append(fut.result())
            if i % 4 == 0 or i == games:
                print(f"  {i}/{games} done", flush=True)
    return out


def report(games: list[dict], entry: dict, mode: str) -> bool:
    n = len(games)
    me = games[0]["me"]
    wins = sum(1 for g in games if g["won"])
    logged = entry["result"]["verdict"]
    print(f"\n-- {mode} results --")
    print(f"picking seat {me}  wins {wins}/{n} = {wins/n:.0%}  avg VP {_avg([g['me_vp'] for g in games]):.1f}")
    print(f"logged trainer (same opening): win {logged['master_win']:.0%}  VP {logged['master_vp']:.1f}")
    print(f"winners: {dict(Counter(g['winner'] for g in games))}")
    offers = _avg([g["offers"] for g in games])
    confirms = _avg([g["confirms"] for g in games])
    print(
        f"avg offers {offers:.0f}/game ({offers / 4:.1f}/player)  "
        f"rejects {_avg([g['rejects'] for g in games]):.0f}  "
        f"confirms {confirms:.1f}/game (~{confirms / 2:.1f} completed/player)  "
        f"maritime {_avg([g['maritime'] for g in games]):.1f}  "
        f"discards {_avg([g['discards'] for g in games]):.1f}"
    )
    print(
        f"avg me cities {_avg([g['me_cities'] for g in games]):.2f}  "
        f"me devs {_avg([g['me_devs'] for g in games]):.1f}  "
        f"max spent_offers/turn peak {_avg([g['max_spent'] for g in games]):.1f}"
    )
    rm = sum(g["robber_moves"] for g in games) or 1
    print(f"robber on leader {sum(g['robber_leader'] for g in games)/rm:.0%}")

    # Hygiene gates for self-play trust (tuned from FINDINGS + our a99 disaster).
    avg_offers = _avg([g["offers"] for g in games])
    avg_confirms = _avg([g["confirms"] for g in games])
    avg_discards = _avg([g["discards"] for g in games])
    leader_rate = sum(g["robber_leader"] for g in games) / rm
    city_games = sum(1 for g in games if g["me_cities"] >= 1) / n
    checks = [
        ("offers/player ~25-40 (no thrash)", 20 <= avg_offers / 4 <= 50, f"{avg_offers / 4:.1f}"),
        ("completed/player ~8-12", 6 <= avg_confirms / 2 <= 16, f"{avg_confirms / 2:.1f}"),
        ("discards/game < 40 (~10/seat)", avg_discards < 40, f"{avg_discards:.1f}"),
        ("robber on leader >= 70%", leader_rate >= 0.70, f"{leader_rate:.0%}"),
        ("picking seat cities in >=40% games", city_games >= 0.40, f"{city_games:.0%}"),
    ]
    # Win rate: within 20 points of logged, or at least 15% absolute (opening not a trap).
    logged_win = logged["master_win"]
    emp = wins / n
    checks.append(
        (
            f"master win within 20pts of logged ({logged_win:.0%}) or >=15%",
            abs(emp - logged_win) <= 0.20 or emp >= 0.15,
            f"{emp:.0%}",
        )
    )
    ok = True
    print("\n-- trust checklist --")
    for name, passed, val in checks:
        mark = "PASS" if passed else "FAIL"
        if not passed:
            ok = False
        print(f"  [{mark}] {name}  ({val})")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=24)
    parser.add_argument("--line", type=int, default=-1)
    parser.add_argument("--compare-a99", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()

    entry = load_entry(args.line)
    if entry["pick"] != 1:
        raise SystemExit("trust_bots.py expects a pick-1 history line")
    m = entry["result"]["master"]
    print(f"{entry['time']}  master node {m['node']} road {m['road']}  {m['tiles']}")
    print(f"import catan_openings.v89 settings: will use c2 (OFFER_CAP=2) in workers")

    c2 = run_mode(args.line, args.games, "c2", args.workers)
    ok = report(c2, entry, "c2")
    if args.compare_a99:
        a99 = run_mode(args.line, min(args.games, 8), "a99", args.workers)
        report(a99, entry, "a99")

    if not ok:
        sys.exit(1)
    print("\nTrust bar: PASS (c2)")


if __name__ == "__main__":
    main()
