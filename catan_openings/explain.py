"""Turn a simulated master pick into a master-level explanation.

The simulation decides which corner is best; this module measures what separates that corner
from the alternatives (scarcity, number spread, robber exposure, expansion room, synergy with
the first settlement, ports, denial) and words it the way a strong player would.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
from catanatron.game import Game
from catanatron.models.board import STATIC_GRAPH
from catanatron.models.player import Color

from .board import build_port_map
from .lookahead import SetupOutlook, road_reach, target_value
from .master import (
    RESOURCE_ORDER,
    PickRecommendation,
    dots,
    legal_settlements,
    node_dots,
    node_resource_dots,
    node_tiles_text,
    own_settlements,
    resource_supply,
    scarce_resources,
)
from .planner import PICKS_PER_BOARD
from .simulate import PlayoutStats


def seat_label(seat_order, color: Color) -> str:
    return f"Player {seat_order.index(color) + 1} ({color.value})"


@dataclass
class Facts:
    node: int
    dots: int
    res: dict[str, int]
    numbers: list[int]
    duplicate_numbers: list[int]
    biggest_tile: tuple[str, int, float] | None  # resource, number, share of the corner's dots
    touches_desert: bool
    num_tiles: int
    port: str | None
    port_match: bool
    expansion: list[tuple[int, int]]  # open corners two roads away (node, dots), best first
    opponents_near: list[Color]


@dataclass
class Context:
    game: Game
    map_: object
    color: Color
    seat_order: tuple[Color, ...]
    pick: int
    legal: list[int]
    supply: dict[str, int]
    scarce: list[str]  # scarcest first
    good_access: dict[str, list[int]]
    max_dots: int
    first_node: int | None
    placements_before_next: int
    leftovers: set[int]  # corners still buildable once the bots finish the setup after the master pick
    taken_by: dict[int, Color]  # corner -> opponent who builds on or next to it during that setup
    next_options: list[int] | None  # corners projected open at this player's next settlement
    runs: int  # projected setups behind the counts below
    open_after: dict[int, int]  # corner -> in how many projected setups it is still open afterwards
    opponent_settlements: list[set[int]]  # per projected setup: settlements the other players add


def _distance_two(node: int) -> set[int]:
    near = set(STATIC_GRAPH.neighbors(node))
    far = {m for nb in near for m in STATIC_GRAPH.neighbors(nb)}
    return far - near - {node}


def facts_for(ctx: Context, node: int) -> Facts:
    map_ = ctx.map_
    board = ctx.game.state.board
    tiles = map_.adjacent_tiles.get(node, [])
    numbers = [t.number for t in tiles if t.resource is not None]
    total = node_dots(map_, node)
    biggest = None
    producing = [t for t in tiles if t.resource is not None]
    if producing and total:
        top = max(producing, key=lambda t: dots(t.number))
        biggest = (str(top.resource), top.number, dots(top.number) / total)
    port = build_port_map(map_).get(node)
    res = node_resource_dots(map_, node)

    blocked = {node} | set(STATIC_GRAPH.neighbors(node))
    expansion = sorted(
        (
            (m, node_dots(map_, m))
            for m in _distance_two(node)
            if m in board.board_buildable_ids and m not in blocked
        ),
        key=lambda x: -x[1],
    )

    within = nx.single_source_shortest_path_length(STATIC_GRAPH, node, cutoff=3)
    opponents = []
    for other, (c, _kind) in board.buildings.items():
        if c != ctx.color and other in within and c not in opponents:
            opponents.append(c)

    return Facts(
        node=node,
        dots=total,
        res=res,
        numbers=numbers,
        duplicate_numbers=sorted({n for n in numbers if numbers.count(n) > 1}),
        biggest_tile=biggest,
        touches_desert=any(t.resource is None for t in tiles),
        num_tiles=len(tiles),
        port=port,
        port_match=port not in (None, "3:1") and res.get(port, 0) > 0,
        expansion=expansion,
        opponents_near=opponents,
    )


def build_context(
    game: Game,
    seat_order,
    pick: int,
    legal: list[int],
    outlook: SetupOutlook | None = None,
) -> Context:
    map_ = game.state.board.map
    color = game.state.current_color()
    supply = resource_supply(map_)
    seat = seat_order.index(color) + 1
    mine = own_settlements(game, color)
    if pick <= 4:
        second_pick = PICKS_PER_BOARD + 1 - seat
        before_next = second_pick - pick - 1
    else:
        before_next = 0
    return Context(
        game=game,
        map_=map_,
        color=color,
        seat_order=seat_order,
        pick=pick,
        legal=legal,
        supply=supply,
        scarce=scarce_resources(supply),
        good_access={
            r: [n for n in legal if node_resource_dots(map_, n).get(r, 0) >= 4] for r in RESOURCE_ORDER
        },
        max_dots=max(node_dots(map_, n) for n in legal),
        first_node=mine[0] if mine else None,
        placements_before_next=before_next,
        leftovers=outlook.leftovers if outlook else set(legal),
        taken_by=outlook.taken_by if outlook else {},
        next_options=outlook.next_options if outlook else None,
        runs=outlook.runs if outlook else 1,
        open_after=outlook.open_after if outlook else {n: 1 for n in legal},
        opponent_settlements=outlook.opponent_settlements if outlook else [set()],
    )


def _list(items) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _cap(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _port_text(settlement_res: dict[str, int], port: str, target_res: dict[str, int] | None = None) -> str:
    """A 2:1 port counts when the settlement or the spot the road is going to produces 4+ dots of it."""
    if port == "3:1":
        return "a 3:1 port (any 3 of a kind for 1 card)"
    target_res = target_res or {}
    have = settlement_res.get(port, 0)
    there = target_res.get(port, 0)
    if there >= 4 and have >= 4:
        return (
            f"the 2:1 {port} port, which matches this corner's {have} {port} dots "
            f"and the {there} {port} dots on that spot"
        )
    if there >= 4:
        return f"the 2:1 {port} port, which matches the {there} {port} dots on that spot"
    if have >= 4:
        return f"the 2:1 {port} port, which matches this corner's {have} {port} dots"
    return f"the 2:1 {port} port (worth little here: neither this corner nor that spot makes much {port})"


def _strong_hexes(ctx: Context, node: int) -> set:
    """Hexes of 3 or more dots touching `node`. Shared tile objects, so set difference is shared-or-not."""
    return {
        t for t in ctx.map_.adjacent_tiles.get(node, [])
        if t.resource is not None and dots(t.number) >= 3
    }


def _after_pick(ctx: Context, node: int) -> list[int]:
    """Corners still legal once `node` is settled (itself and its neighbors are gone)."""
    gone = {node} | set(STATIC_GRAPH.neighbors(node))
    return [n for n in ctx.legal if n not in gone]


def _demand(ctx: Context, node: int) -> tuple[int, list[int]]:
    """The corners the seats before your next settlement are choosing from.

    Returns (dot line, corners at or above it). The line is the dots of the last corner they
    would need if they took the richest ones still open. A spot below that line, and not next
    to one of those corners, is what they leave.
    """
    rest = _after_pick(ctx, node)
    n_picks = ctx.placements_before_next
    if n_picks <= 0 or not rest:
        return 0, []
    ranked = sorted(rest, key=lambda n: (-node_dots(ctx.map_, n), n))
    line = node_dots(ctx.map_, ranked[min(n_picks, len(ranked)) - 1])
    return line, [n for n in rest if node_dots(ctx.map_, n) >= line]


def _spot(ctx: Context, n: int) -> str:
    return f"node {n} ({node_dots(ctx.map_, n)} dots: {node_tiles_text(ctx.map_, n)})"


def _in_runs(k: int, runs: int) -> str:
    if k == runs:
        return f"all {runs} projected setups" if runs > 1 else "the projected setup"
    return f"{k} of {runs} projected setups"


def _corner(ctx: Context, n: int) -> str:
    return f"node {n} ({node_dots(ctx.map_, n)} dots)"


def _scarce_hexes(ctx: Context, node: int, resource: str):
    return [
        t for t in ctx.map_.adjacent_tiles[node]
        if t.resource is not None and str(t.resource) == resource and dots(t.number) >= 3
    ]


def _hex_control(ctx: Context, m: Facts, held: list[str], clearly_worse, mentioned: set[int]) -> list[str]:
    """For each scarce hex this corner sits on: which other corners of that hex it blocks, and
    whether the hex stays shared. Adds the blocked corners it names to `mentioned`."""
    board = ctx.game.state.board
    near = set(STATIC_GRAPH.neighbors(m.node))
    texts = []
    for r in held:
        for tile in _scarce_hexes(ctx, m.node, r):
            corners = [n for n in set(tile.nodes.values()) if n != m.node and n in board.board_buildable_ids]
            blocked = sorted(
                (n for n in corners if n in near and node_dots(ctx.map_, n) >= 6), key=lambda n: -node_dots(ctx.map_, n)
            )
            others = sorted((n for n in corners if n not in near), key=lambda n: -node_dots(ctx.map_, n))
            best_left = node_dots(ctx.map_, others[0]) if others else 0
            if not blocked or node_dots(ctx.map_, blocked[0]) < 8 or node_dots(ctx.map_, blocked[0]) <= best_left:
                continue
            mentioned.update(blocked)
            name = f"{r} {tile.number}"
            text = f"It blocks the other good {name} corners: {_list(_corner(ctx, n) for n in blocked)}."
            richer = [n for n in blocked if node_dots(ctx.map_, n) > m.dots and clearly_worse(n)]
            if richer:
                text += (
                    f" {_list(f'Node {n}' for n in richer)} "
                    f"{'has' if len(richer) == 1 else 'have'} more dots, but lost clearly on the same dice."
                )
            if not others:
                text += f" Nobody else can settle on {name}."
            else:
                shared = sum(1 for opp in ctx.opponent_settlements if opp & set(others))
                if shared:
                    text += f" An opponent still settles on that hex in {_in_runs(shared, ctx.runs)}."
                else:
                    text += " What stays open on that hex is weaker."
            texts.append(text)
    return texts


def _blocked_resource_corners(ctx: Context, m: Facts, resources: list[str]) -> list[int]:
    """Neighbors this settlement deletes that carry one of `resources` in real quantity."""
    found = []
    for node in STATIC_GRAPH.neighbors(m.node):
        if node not in ctx.legal or node_dots(ctx.map_, node) < 7:
            continue
        res = node_resource_dots(ctx.map_, node)
        if any(res.get(r, 0) >= 3 and r in resources for r in resources):
            found.append(node)
    return sorted(found, key=lambda n: -node_dots(ctx.map_, n))


def _missed_scarce(ctx: Context, m: Facts, rec: PickRecommendation, missed: list[str], clearly_worse) -> list[str]:
    """The pick does not really produce a scarce resource. Say so when the corners that do were tested
    and lost, including what they lack and whether they block each other."""
    texts = []
    mine = [r for r in RESOURCE_ORDER if m.res.get(r, 0) >= 3]
    for r in missed:
        holders = [
            c for c in rec.candidates
            if c.node != m.node and node_resource_dots(ctx.map_, c.node).get(r, 0) >= 3 and clearly_worse(c.node)
        ]
        if not holders:
            continue
        holders.sort(key=lambda c: (-node_dots(ctx.map_, c.node), -c.stats.games))
        shown = holders[:2]
        tiny = [
            t for t in ctx.map_.adjacent_tiles[m.node]
            if t.resource is not None and str(t.resource) == r and 0 < dots(t.number) < 3
        ]
        if tiny:
            spot = f"only touches {r} {tiny[0].number} ({dots(tiny[0].number)} dot{'s' if dots(tiny[0].number) != 1 else ''})"
        else:
            spot = f"has no {r}"
        names = _list(f"node {c.node} ({node_tiles_text(ctx.map_, c.node)})" for c in shown)
        text = (
            f"{r} is scarce ({ctx.supply[r]} dots), and this corner {spot}, so it is not a {r} spot. "
            f"The {r} spots are {names}."
        )
        notes = []
        if len(shown) == 2 and shown[1].node not in STATIC_GRAPH.neighbors(shown[0].node):
            notes.append("taking one leaves the other open")
        piles = _blocked_resource_corners(ctx, m, mine)
        left_open = [
            n for n in piles
            if all(n not in STATIC_GRAPH.neighbors(c.node) and n != c.node for c in shown)
        ]
        mine_hexes = _strong_hexes(ctx, m.node)
        left_open = [n for n in left_open if _strong_hexes(ctx, n) - mine_hexes]
        if left_open:
            notes.append(
                f"{'it leaves' if len(shown) == 1 else 'they leave'} "
                f"{_list(_corner(ctx, n) for n in left_open[:2])} open for someone else"
            )
        if notes:
            sentence = ", and ".join(notes)
            text += " " + sentence[0].upper() + sentence[1:] + "."
        texts.append(text)
    return texts


def _master_reasons(ctx: Context, m: Facts, rec: PickRecommendation) -> list[str]:
    """Bullets for why the master picks this corner."""
    out: list[tuple[str, str]] = []
    best = rec.candidates[0]
    tested = {c.node: c.stats for c in rec.candidates}
    already_named: set[int] = set()

    def clearly_worse(n: int) -> bool:
        return n in tested and not best.stats.tied_with(tested[n]) and best.stats.strength > tested[n].strength

    if m.dots < ctx.max_dots and rec.top_dots_node in rec.tied:
        out.append((
            "non_obvious",
            f"Not the highest-pip corner: node {rec.top_dots_node} has {ctx.max_dots} dots, this one {m.dots}. "
            "The two are statistically tied, so this is a preference, not a rule; the points below are why "
            "the simulation leaned this way.",
        ))
    elif m.dots < ctx.max_dots:
        top = rec.top_dots_node
        top_res = node_resource_dots(ctx.map_, top)
        main_r, main_d = max(top_res.items(), key=lambda kv: kv[1])
        top_share = main_d / ctx.max_dots
        my_share = max(m.res.values()) / m.dots
        if clearly_worse(top) and top_share >= 0.6 and my_share <= top_share - 0.2:
            mine = [r for r in RESOURCE_ORDER if r in m.res]
            lacks = [r for r in mine if r not in top_res]
            text = (
                f"Not the highest-pip corner: node {top} has {ctx.max_dots} dots, but {main_d} of them are "
                f"{main_r}, and too much of one resource mostly gets traded away at a loss. "
            )
            if lacks == mine:
                text += f"This corner's {m.dots} dots are {_list(mine)}, none of which node {top} makes"
            else:
                text += f"This corner spreads {m.dots} dots over {_list(mine)}"
                if lacks:
                    text += f", including the {_list(lacks)} node {top} does not make"
            text += "."
        else:
            gap = ctx.max_dots - m.dots
            text = (
                f"Not the highest-pip corner: the richest open corner has {ctx.max_dots} dots, this one "
                f"{m.dots}. A master gives up {gap} {'dot' if gap == 1 else 'dots'} on purpose for the reasons below."
            )
        out.append(("non_obvious", text))
    else:
        out.append(("production", f"{m.dots} dots: the most production still open on the board."))

    held = [r for r in ctx.scarce if m.res.get(r, 0) >= 3]
    hex_blocked: set[int] = set()
    if held:
        if len(ctx.scarce) > 1:
            intro = (
                f"{_list(ctx.scarce)} are the scarce resources on this board "
                f"({_list(str(ctx.supply[r]) for r in ctx.scarce)} dots in total)."
            )
        else:
            intro = f"{held[0]} is the scarcest resource on this board ({ctx.supply[held[0]]} dots in total)."
        holds = _list(f"{m.res[r]} of the {ctx.supply[r]} {r} dots" for r in held)
        text = f"{intro} This corner holds {holds}. Nobody trades a scarce resource to you cheaply."
        out.append(("scarcity", text))
        if ctx.pick < PICKS_PER_BOARD:
            out.extend(("hex_control", t) for t in _hex_control(ctx, m, held, clearly_worse, hex_blocked))
    missed = [r for r in ctx.scarce if m.res.get(r, 0) < 3]
    if missed and ctx.pick < PICKS_PER_BOARD:
        out.extend(("scarcity", t) for t in _missed_scarce(ctx, m, rec, missed, clearly_worse))
    for text in _missing_resource_lines(ctx, m, rec.road):
        out.append(("followup", text))
    for r, d in sorted(m.res.items(), key=lambda kv: -kv[1]):
        n_access = len(ctx.good_access[r])
        if r not in ctx.scarce and d >= 4 and n_access <= 3:
            out.append((
                "scarcity",
                f"One of only {n_access} open corners with real {r} access; it will not come back around the snake.",
            ))
            break

    if ctx.first_node is not None:
        first_res = set(node_resource_dots(ctx.map_, ctx.first_node))
        filled = [r for r in RESOURCE_ORDER if r in m.res and r not in first_res]
        combined = first_res | set(m.res)
        if filled:
            text = f"Fills what your first settlement (node {ctx.first_node}) lacks: {_list(filled)}."
            if len(combined) == 5:
                text += " Together they produce all five resources."
            out.append(("synergy", text))
        first_numbers = {t.number for t in ctx.map_.adjacent_tiles[ctx.first_node] if t.number}
        shared = sorted(first_numbers & set(m.numbers))
        if not shared and m.numbers:
            out.append((
                "synergy",
                "Shares no number with your first settlement, so your income is spread over more dice rolls.",
            ))
        hand = [str(t.resource) for t in ctx.map_.adjacent_tiles[m.node] if t.resource is not None]
        if hand:
            extra = ""
            if "WOOD" in hand and "BRICK" in hand:
                extra = " Wood + brick in hand means a road on your first turn."
            elif "WHEAT" in hand and "ORE" in hand:
                extra = " Wheat + ore in hand is a head start on a development card or city."
            out.append(("synergy", f"Starting hand: {_list(hand)}.{extra}"))

    if m.res.get("ORE", 0) >= 3 and m.res.get("WHEAT", 0) >= 3:
        text = "Ore + wheat on one corner: the city engine (a city costs 3 ore + 2 wheat) and the base for development cards."
        if m.res.get("SHEEP", 0) >= 3:
            text = "Ore, wheat and sheep: the classic city and development-card build, the strongest long-game plan."
        out.append(("archetype_ows", text))
    elif m.res.get("WOOD", 0) >= 3 and m.res.get("BRICK", 0) >= 3:
        out.append((
            "archetype_wb",
            "Wood + brick on one corner: you can build a road as soon as those two are rolled.",
        ))

    distinct = sorted(set(m.numbers))
    if len(m.numbers) >= 3 and not m.duplicate_numbers and not {2, 12} & set(m.numbers):
        out.append((
            "numbers",
            f"Three different numbers ({_list(str(n) for n in distinct)}): income on more rolls, and a single robber can't freeze it.",
        ))

    if m.port_match:
        out.append(("port", f"On the 2:1 {m.port} port while producing {m.port}: every surplus trades at 2:1."))
    elif m.port == "3:1":
        out.append(("port", "On a 3:1 port: flexible trading for the whole game."))

    port_map = build_port_map(ctx.map_)
    reach = road_reach(m.node, rec.road)
    surviving = [n for n in reach if n in ctx.leftovers]
    good = [n for n in surviving if node_dots(ctx.map_, n) >= 7]
    ports = [n for n in surviving if n in port_map]
    after = "" if ctx.pick >= PICKS_PER_BOARD else " after the setup"
    if not good and not ports:
        out.append((
            "expansion_weak",
            f"Trade-off: little room to grow{after}. The good corners nearby will be taken, so this corner is "
            "about its production now, not about expanding.",
        ))

    if ctx.pick < PICKS_PER_BOARD:
        ranked_dots = sorted((node_dots(ctx.map_, n) for n in ctx.legal), reverse=True)
        cutoff = max(8, m.dots - 1, ranked_dots[min(5, len(ranked_dots) - 1)])
        strong = [n for n in STATIC_GRAPH.neighbors(m.node) if n in ctx.legal and node_dots(ctx.map_, n) >= cutoff]
        pile = [
            n for n in STATIC_GRAPH.neighbors(m.node)
            if n in ctx.legal and n not in strong and node_dots(ctx.map_, n) >= 7
            and any(node_resource_dots(ctx.map_, n).get(r, 0) >= 5 and m.res.get(r, 0) >= 3 for r in RESOURCE_ORDER)
        ]
        richer = [n for n in strong if node_dots(ctx.map_, n) > m.dots and clearly_worse(n)]
        blocked = [n for n in strong if node_dots(ctx.map_, n) <= m.dots] + richer + pile
        richer = [n for n in richer if n not in hex_blocked and n not in already_named]
        blocked = [n for n in blocked if n not in hex_blocked and n not in already_named]
        mine_hexes = _strong_hexes(ctx, m.node)
        blocked = [n for n in blocked if _strong_hexes(ctx, n) - mine_hexes]
        if blocked:
            blocked.sort(key=lambda n: -node_dots(ctx.map_, n))
            corners = _list(f"node {n} ({node_dots(ctx.map_, n)} dots: {node_tiles_text(ctx.map_, n)})" for n in blocked)
            text = (
                f"It blocks {corners}: nobody can build next to you, "
                f"so the players after you lose {'that spot' if len(blocked) == 1 else 'those spots'}."
            )
            out.append(("denial", text))

    others = [n for n in rec.tied if not (n == rec.top_dots_node and m.dots < ctx.max_dots)]
    if others:
        port_map = build_port_map(ctx.map_)
        corners = _list(
            f"node {n} ({node_dots(ctx.map_, n)} dots: {node_tiles_text(ctx.map_, n)}"
            + (f", {port_map[n]} port" if n in port_map else "") + ")"
            for n in others
        )
        out.append(("close_call", f"Close call: {corners}."))
    return [t for _, t in out]


def _road_aim(ctx: Context, settlement: int, road: tuple[int, int]):
    """The corner the road is aimed at, and stronger 2-away corners a demand spot removes.

    A target has to stay open in most setups and have at least 7 dots. Returns
    (target or None, reach, blocked) where blocked is (corner, blocker) pairs.
    """
    board = ctx.game.state.board
    reach = road_reach(settlement, road)
    open_now = [n for n in reach if n in board.board_buildable_ids]
    # A target counts only when it is still open in most setups. One run is not a plan.
    survive = [n for n in open_now if n in ctx.leftovers and node_dots(ctx.map_, n) >= 5]
    _line, demand = _demand(ctx, settlement)
    demand_set = set(demand)
    blocked = []
    for n in open_now:
        if reach[n] != 2 or node_dots(ctx.map_, n) < 7 or n in ctx.leftovers:
            continue
        blockers = [
            m for m in STATIC_GRAPH.neighbors(n)
            if m in demand_set and m not in (settlement, n)
        ]
        if blockers:
            blocked.append((n, max(blockers, key=lambda m: (node_dots(ctx.map_, m), -m))))
    target = max(
        survive,
        key=lambda n: (node_dots(ctx.map_, n) >= 7, target_value(ctx.map_, settlement, n, reach[n])),
        default=None,
    )
    if target is not None and node_dots(ctx.map_, target) < 7:
        target = None
    return target, reach, blocked


def _strong_open(ctx: Context, settlement: int, resource: str) -> list[int]:
    """Corners of 7 or more dots, with real `resource`, still legal after settling here."""
    return [
        n for n in _after_pick(ctx, settlement)
        if node_resource_dots(ctx.map_, n).get(resource, 0) >= 3 and node_dots(ctx.map_, n) >= 7
    ]


def _spread_examples(ctx: Context, nodes: list[int], limit: int = 3) -> list[int]:
    """Richest corners in `nodes` that do not touch each other, up to `limit`."""
    ranked = sorted(nodes, key=lambda n: (-node_dots(ctx.map_, n), n))
    picked = []
    for n in ranked:
        if any(n in STATIC_GRAPH.neighbors(p) for p in picked):
            continue
        picked.append(n)
        if len(picked) == limit:
            break
    return picked


def _missing_resource_lines(ctx: Context, m: Facts, road: tuple[int, int]) -> list[str]:
    """Where each resource this corner does not make can come from later.

    Three labels, and no corner names. Down this road: an assumed corner two roads
    away, or the road's target, has real production of it. Second settlement: the
    good corners do not touch and sit outside the spots the seats before you take.
    Anything else is the risky one.
    """
    missed = [r for r in RESOURCE_ORDER if m.res.get(r, 0) < 3]
    if not missed:
        return []
    target, reach, _blocked = _road_aim(ctx, m.node, road)
    board = ctx.game.state.board
    open_now = [n for n in reach if n in board.board_buildable_ids]
    _line, demand = _demand(ctx, m.node)
    demand_set = set(demand)
    sources = [
        n for n in open_now
        if reach[n] == 2
        and node_dots(ctx.map_, n) >= 7
        and _taker(ctx, n, demand_set, m.node) is None
    ]
    if target is not None and target not in sources:
        sources.append(target)
    on_road = [
        r for r in missed
        if any(node_resource_dots(ctx.map_, n).get(r, 0) >= 3 for n in sources)
    ]
    texts = []
    if on_road:
        verb = "comes" if len(on_road) == 1 else "come"
        texts.append(f"{_list(on_road)} {verb} later, down this road.")
    if ctx.placements_before_next <= 0:
        return texts

    covered = set(demand_set)
    for spot in demand_set:
        covered.update(STATIC_GRAPH.neighbors(spot))
    assume = []
    risky = []
    for resource in missed:
        if resource in on_road:
            continue
        good = _strong_open(ctx, m.node, resource)
        safe = [n for n in good if n not in covered]
        if resource not in ctx.scarce and len(safe) >= 2 and len(_spread_examples(ctx, good, 2)) >= 2:
            assume.append(resource)
        else:
            risky.append(resource)
    if assume:
        texts.append(f"Assume the second settlement gets {_list(assume)}.")
    if len(risky) == 1:
        texts.append(f"{risky[0]} is the risky one.")
    elif risky:
        texts.append(f"{_list(risky)} are the risky ones.")
    return texts


def _side_port_lines(
    ctx: Context,
    settlement: int,
    reach: dict[int, int],
    open_now: list[int],
    port_map: dict,
    skip: set[int],
) -> list[str]:
    """A 2:1 that matches, or a 3:1, on another corner two roads down this same road.

    The corner can be too small to be the target. A 2:1 matches when the settlement or that
    corner produces 4 or more dots of the port's resource.
    """
    here = node_resource_dots(ctx.map_, settlement)
    spots = sorted(
        (n for n in open_now if reach.get(n) == 2 and n not in skip and n in port_map),
        key=lambda n: (-node_dots(ctx.map_, n), n),
    )
    lines = []
    for n in spots:
        port = port_map[n]
        there = node_resource_dots(ctx.map_, n)
        if port != "3:1" and here.get(port, 0) < 4 and there.get(port, 0) < 4:
            continue
        lines.append(
            f"It also reaches {_spot(ctx, n)}, {reach[n]} roads away, on {_port_text(here, port, there)}."
        )
    return lines


def _taker(ctx: Context, node: int, demand_set: set[int], settlement: int) -> int | None:
    """A corner the seats before you may take that sits next to `node` and removes it."""
    blockers = [
        m for m in STATIC_GRAPH.neighbors(node)
        if m in demand_set and m not in (settlement, node)
    ]
    if not blockers:
        return None
    return max(blockers, key=lambda m: (node_dots(ctx.map_, m), -m))


def _road_text(ctx: Context, settlement: int, road: tuple[int, int]) -> tuple[str, bool, bool]:
    port_map = build_port_map(ctx.map_)
    _target, reach, blocked = _road_aim(ctx, settlement, road)
    _line, demand = _demand(ctx, settlement)
    demand_set = set(demand)
    board = ctx.game.state.board
    open_now = [n for n in reach if n in board.board_buildable_ids]
    name = f"Road {road[0]}-{road[1]}"
    twos = sorted(
        (n for n in open_now if reach[n] == 2 and node_dots(ctx.map_, n) >= 7),
        key=lambda n: (-node_dots(ctx.map_, n), n),
    )
    if twos:
        assumed = []
        taken = []
        for n in twos:
            blocker = _taker(ctx, n, demand_set, settlement)
            if blocker is None:
                assumed.append(n)
            else:
                taken.append((n, blocker))
        sentences = []
        if assumed:
            how = {1: "it is", 2: "both are"}.get(len(assumed), "they are")
            sentences.append(
                f"{name} reaches {_list(_spot(ctx, n) for n in assumed)}, 2 roads away. "
                f"Assume {how} available."
            )
        for n, blocker in taken:
            sentences.append(
                f"{_cap(_spot(ctx, n))} is 2 roads away, but node {blocker} is next to it, "
                "so a settlement there takes it."
            )
        sentences.extend(_side_port_lines(ctx, settlement, reach, open_now, port_map, set(twos)))
        # The corners are named, so the generic "corners they leave alone" line is not added.
        return " ".join(sentences), bool(assumed), True

    if _target is None:
        text = f"{name} matters little here"
        if blocked:
            n, blocker = max(blocked, key=lambda item: (node_dots(ctx.map_, item[0]), -item[0]))
            text += (
                f". {_cap(_spot(ctx, n))} is {reach[n]} roads away, but node {blocker} is next to it, "
                f"so a settlement there takes node {n}"
            )
        text += ". The settlement itself is the point."
        extra = _side_port_lines(ctx, settlement, reach, open_now, port_map, set())
        if extra:
            text += " " + " ".join(extra)
        return text, False, bool(extra)

    here = node_resource_dots(ctx.map_, settlement)
    there = node_resource_dots(ctx.map_, _target)
    sentence = f"{name} heads toward {_spot(ctx, _target)}, {reach[_target]} roads away"
    adds = [r for r in RESOURCE_ORDER if here.get(r, 0) < 3 and there.get(r, 0) >= 3]
    if adds:
        sentence += f". Node {_target} is the {_list(adds)} this corner does not have"
    if _target in port_map:
        sentence += f". Node {_target} sits on {_port_text(here, port_map[_target], there)}"
    sentence += "."
    extra = _side_port_lines(ctx, settlement, reach, open_now, port_map, {_target})
    return " ".join([sentence, *extra]), True, True


def build_result(
    *,
    game: Game,
    seat_order,
    rec: PickRecommendation,
    user_node: int | None,
    user_road: tuple[int, int] | None,
    user_stats: PlayoutStats | None,
) -> dict:
    legal = legal_settlements(game)
    ctx = build_context(game, seat_order, rec.pick_number, legal, rec.outlook)
    stats_by_node = {c.node: c.stats for c in rec.candidates}
    master = rec.candidates[0]

    verdict = {"settlement": "skipped", "road": None}
    if user_node is not None:
        u_stats = user_stats or stats_by_node.get(user_node)
        if user_node == master.node:
            verdict["settlement"] = "exact"
        elif u_stats and master.stats.close_to(u_stats):
            verdict["settlement"] = "close"
        else:
            verdict["settlement"] = "wrong"
        verdict["user_win"] = u_stats.win_rate if u_stats else None
        verdict["user_vp"] = u_stats.avg_vp if u_stats else None
        verdict["user_games"] = u_stats.games if u_stats else 0
        if user_road is not None and user_node == master.node:
            verdict["road"] = "exact" if tuple(sorted(user_road)) == rec.road else "wrong"
    verdict["master_win"] = master.stats.win_rate
    verdict["master_vp"] = master.stats.avg_vp

    return {
        "ready": True,
        "player": seat_label(seat_order, rec.color),
        "master": {"node": master.node, "road": list(rec.road), "tiles": master.tiles, "dots": master.dots, "port": master.port},
        "user": {"node": user_node, "road": list(user_road) if user_road else None},
        "verdict": verdict,
        "why": [],
        "road_why": [],
        "strategies": rec.strategies,
        "candidates": [
            _candidate_row(c.node, c.dots, c.tiles, c.port, c.stats, c.finalist, c.node in rec.tied, list(c.tags))
            if not (c.node == user_node and user_stats is not None) else
            _candidate_row(c.node, c.dots, c.tiles, c.port, user_stats, c.finalist,
                           master.stats.close_to(user_stats), list(c.tags), yours=True)
            for c in rec.candidates
        ]
        + (
            [_candidate_row(
                user_node,
                node_dots(ctx.map_, user_node),
                node_tiles_text(ctx.map_, user_node),
                build_port_map(ctx.map_).get(user_node, "-"),
                user_stats,
                False,
                master.stats.close_to(user_stats),
                [],
                yours=True,
            )]
            if user_node is not None and user_stats is not None and user_node not in stats_by_node
            else []
        ),
    }


def _finish_avg(stats: PlayoutStats) -> dict | None:
    details = list(stats.details.values())
    if not details:
        return None
    n = len(details)
    return {
        "avg_cities": round(sum(d.cities for d in details) / n, 2),
        "avg_settlements": round(sum(d.settlements for d in details) / n, 2),
        "longest_road_rate": round(sum(d.longest_road for d in details) / n, 2),
        "largest_army_rate": round(sum(d.largest_army for d in details) / n, 2),
        "avg_vp_cards": round(sum(d.vp_cards for d in details) / n, 2),
    }


def _candidate_row(node, dots_, tiles, port, stats: PlayoutStats, finalist, tied, tags, yours=False) -> dict:
    return {
        "node": node,
        "dots": dots_,
        "tiles": tiles,
        "port": port,
        "win": stats.win_rate,
        "score": stats.strength,
        "margin": stats.margin,
        "games": stats.games,
        "avg_vp": stats.avg_vp,
        "finalist": finalist,
        "tied": tied,
        "yours": yours,
        "tags": tags,
        "finish": _finish_avg(stats),
    }
