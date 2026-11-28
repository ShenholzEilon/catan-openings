import json
import os
import random
import sys
from collections import Counter

os.environ["PYTHONHASHSEED"] = "0"

from catanatron.models.board import Board
from catanatron.models.enums import ActionType
from catanatron.models.map import CatanMap, Port
from catanatron.state_functions import player_key

from catan_openings.board import GRID_ROWS
from catan_openings.master import node_dots, node_tiles_text
from catan_openings.simulate import new_game as sim_new_game

N = 30


def load_entry(line):
    return json.loads(open("trainer_history.jsonl", encoding="utf-8").read().splitlines()[line])


def rebuild_map(entry):
    map_ = Board().map
    coords = [c for _, row in GRID_ROWS for c in row]
    for coord, (res, num) in zip(coords, entry["tiles"]):
        t = map_.land_tiles[coord]
        t.resource = None if res == "desert" else res.upper()
        t.number = num
    ports = sorted((t for t in map_.tiles.values() if isinstance(t, Port)), key=lambda p: p.id)
    for p, label in zip(ports, entry["ports"]):
        p.resource = None if label == "3:1" else label
    new = CatanMap.from_tiles(map_.tiles)
    bad = [n for n, info in entry["nodes"].items()
           if node_tiles_text(new, int(n)) != info["tiles"] or node_dots(new, int(n)) != info["dots"]]
    assert not bad, f"map mismatch at nodes {bad[:5]}"
    return new


def seeded(g, seed):
    g = g.copy()
    rng = random.Random(seed)
    g.random = rng
    g.state.random = rng
    deck = g.state.development_listdeck
    g.state.development_listdeck = rng.sample(deck, len(deck))
    return g


def setup(g, forced: dict):
    """Finish the setup; `forced` maps color -> list of settlement nodes to use in order."""
    used = Counter()
    while g.state.is_initial_build_phase:
        color = g.state.current_color()
        actions = g.playable_actions
        settle = [a for a in actions if a.action_type == ActionType.BUILD_SETTLEMENT]
        if settle and color.value in forced and used[color] < len(forced[color.value]):
            node = forced[color.value][used[color]]
            used[color] += 1
            g.execute(next(a for a in settle if a.value == node))
        else:
            g.execute(g.state.current_player().decide(g, actions))


def summary(g):
    out = {}
    for node, (c, _k) in g.state.board.buildings.items():
        out.setdefault(c.value, []).append(node)
    return {k: sorted(v) for k, v in out.items()}


def run(base, me, forced, label):
    wins, vps, stats, winners, setups = 0, [], Counter(), Counter(), Counter()
    for seed in range(N):
        g = seeded(base, seed)
        setup(g, forced)
        setups[json.dumps(summary(g), sort_keys=True)] += 1
        robbed, last = 0, -1
        while g.winning_color() is None and g.state.num_turns < 1000:
            if g.state.num_turns != last:
                last = g.state.num_turns
                rob = g.state.board.map.land_tiles[g.state.board.robber_coordinate]
                mine = {n for n, (c, _k) in g.state.board.buildings.items() if c == me}
                robbed += bool(set(rob.nodes.values()) & mine)
            g.play_tick()
        wins += g.winning_color() == me
        k = player_key(g.state, me)
        ps = g.state.player_state
        vps.append(ps[f"{k}_ACTUAL_VICTORY_POINTS"])
        stats.update({
            "settlements": 5 - ps[f"{k}_SETTLEMENTS_AVAILABLE"],
            "cities": 4 - ps[f"{k}_CITIES_AVAILABLE"],
            "roads": 15 - ps[f"{k}_ROADS_AVAILABLE"],
            "longest_road": int(ps[f"{k}_HAS_ROAD"]),
            "largest_army": int(ps[f"{k}_HAS_ARMY"]),
            "knights": ps[f"{k}_PLAYED_KNIGHT"],
            "turns": g.state.num_turns,
            "robbed_turns": robbed,
        })
        winners[g.winning_color().value if g.winning_color() else "none"] += 1
    print(f"\n=== {label}: {me.value} wins {wins}/{N}, avg VP {sum(vps) / N:.1f}")
    print("  avg per game:", {k: round(v / N, 1) for k, v in stats.items()})
    print("  winners:", dict(winners))
    for s, k in setups.most_common(2):
        print(f"  setup ({k}x):")
        for color, ns in json.loads(s).items():
            print(f"    {color:6} " + " | ".join(f"{n}: {node_tiles_text(base.state.board.map, n)} ({node_dots(base.state.board.map, n)}d)" for n in ns))


if __name__ == "__main__":
    entry = load_entry(-1)
    map_ = rebuild_map(entry)
    base = sim_new_game(map_, seed=0)
    me = base.state.current_color()
    print("map rebuilt OK; seat 1 is", me.value)
    opp_from_19 = {"BLUE": [12, 18], "RED": [1, 14], "WHITE": [8, 22]}
    run(base, me, {me.value: [19]}, "A: you take 19, bots do the rest")
    run(base, me, {me.value: [21]}, "B: you take 21, bots do the rest")
    run(base, me, {me.value: [21, 10], **opp_from_19}, "C: you take 21, opponents forced onto their spots from A")
