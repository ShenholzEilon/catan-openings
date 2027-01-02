"""Play with settlers_of_catan_rl's v89w net (depth-2 expectimax + trade search).

Uses the published `web/public/models/v89w.bin` weights and their Rust engine
(`catan_engine`), so we do not need their Intel-XPU torch stack. The Python
side still goes through catanatron Game objects; each decision is answered by
`State.decide_vnet_trades`.

Trade search defaults to **vnets3w40c2x** (their site bot): shortlist 40, best 3
acceptable offers, **stop offering after 2 refusals in a turn**. Uncapped haggling
(`a99`) is strong vs JSettlers but pathological in 4×v89w self-play (~13 offers/turn,
max ~98; FINDINGS 2026-09-30) — that is what our trainer runs.
"""

from __future__ import annotations

import json
import sys
import types
from collections import defaultdict
from contextvars import ContextVar
from pathlib import Path

from catanatron.models.enums import Action, ActionPrompt, ActionType
from catanatron.models.player import Color, Player

ROOT = Path(__file__).resolve().parents[1]
SETTLERS = ROOT / "third_party" / "settlers_of_catan_rl"
WEIGHTS_BIN = SETTLERS / "web" / "public" / "models" / "v89w.bin"
WEIGHTS_JSON = SETTLERS / "web" / "public" / "models" / "v89w.json"

# Site / self-play bot: vnets3w40c2x (wasm.rs VNET_*). Not a99 — see module docstring.
TRADE_K = 3
OFFER_TOP = 40
OFFER_ANY = 0
OFFER_CAP = 2
DEPTH = 2
# PortBuild keeps full c2 search; volume is gated by helpful accept + complete-cap
# (audit ≈26 offers / ≈11.5 completed per player — human ~25–40 / ~8–12).

_net = None
_installed = False


def _stub_sb3() -> None:
    """catan_env imports stable_baselines3 only for VecEnv types we do not use."""
    if "stable_baselines3" in sys.modules:
        return
    sb3 = types.ModuleType("stable_baselines3")
    common = types.ModuleType("stable_baselines3.common")
    vec = types.ModuleType("stable_baselines3.common.vec_env")
    vec.VecEnv = object
    vec.VecEnvWrapper = object
    sys.modules["stable_baselines3"] = sb3
    sys.modules["stable_baselines3.common"] = common
    sys.modules["stable_baselines3.common.vec_env"] = vec


def _ensure_spent_offers() -> None:
    """Their catanatron fork tracks spent_offers; stock catanatron does not."""
    from catanatron.state import State

    if getattr(State, "_v89_spent_patched", False):
        return

    orig = State.__init__

    def init(self, *args, **kwargs):
        orig(self, *args, **kwargs)
        if not hasattr(self, "spent_offers"):
            self.spent_offers = ()
        if not hasattr(self, "completed_trades_turn"):
            self.completed_trades_turn = 0

    State.__init__ = init  # type: ignore[method-assign]
    orig_copy = State.copy

    def copy(self):
        out = orig_copy(self)
        out.spent_offers = tuple(getattr(self, "spent_offers", ()))
        out.completed_trades_turn = getattr(self, "completed_trades_turn", 0)
        return out

    State.copy = copy  # type: ignore[method-assign]
    State._v89_spent_patched = True

    # Track refused / cancelled offers the way their fork does (house rule).
    import catanatron.apply_action as aa

    def wrap_reject(fn):
        def inner(state, action):
            trade = tuple(state.current_trade[:10])
            was_resolving = state.is_resolving_trade
            rec = fn(state, action)
            if was_resolving and not state.is_resolving_trade and trade != (0,) * 10:
                state.spent_offers = (*getattr(state, "spent_offers", ()), trade)
            return rec

        return inner

    def wrap_cancel(fn):
        def inner(state, action):
            trade = tuple(state.current_trade[:10])
            rec = fn(state, action)
            if trade != (0,) * 10:
                state.spent_offers = (*getattr(state, "spent_offers", ()), trade)
            return rec

        return inner

    def wrap_confirm(fn):
        def inner(state, action):
            rec = fn(state, action)
            state.completed_trades_turn = getattr(state, "completed_trades_turn", 0) + 1
            return rec

        return inner

    def wrap_end(fn):
        def inner(state, action):
            rec = fn(state, action)
            state.spent_offers = ()
            state.completed_trades_turn = 0
            return rec

        return inner

    aa.apply_reject_trade = wrap_reject(aa.apply_reject_trade)
    aa.apply_cancel_trade = wrap_cancel(aa.apply_cancel_trade)
    aa.apply_confirm_trade = wrap_confirm(aa.apply_confirm_trade)
    aa.apply_end_turn = wrap_end(aa.apply_end_turn)


def _stub_value_net_constants() -> None:
    """rust_bridge only needs N_FEATURES constants; avoid torch / gym / catan_env."""
    if "value_net" in sys.modules:
        return
    # Same layout as settlers value_net + catan_env.FEATURES extras (+4 board, +21).
    meta = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    n_features = int(meta["n_features"])
    mod = types.ModuleType("value_net")
    mod.N_EXTRA = 21
    mod.N_FEATURES = n_features
    mod.EXTRA_BASE = n_features - mod.N_EXTRA
    mod.N_BASE = mod.EXTRA_BASE - 4
    sys.modules["value_net"] = mod


def _install() -> None:
    global _installed, _net
    if _installed:
        return
    if str(SETTLERS) not in sys.path:
        sys.path.insert(0, str(SETTLERS))
    _stub_sb3()
    _stub_value_net_constants()
    _ensure_spent_offers()
    import catan_engine

    meta = json.loads(WEIGHTS_JSON.read_text(encoding="utf-8"))
    blob = WEIGHTS_BIN.read_bytes()
    _net = catan_engine.ValueNet(list(blob), meta["n_features"], meta["hidden"])
    _installed = True


def value_net():
    _install()
    return _net


# Build types a maritime trade may "complete" (priority: city > settlement > dev > road).
_PORT_BUILD_TYPES = (
    ActionType.BUILD_CITY,
    ActionType.BUILD_SETTLEMENT,
    ActionType.BUY_DEVELOPMENT_CARD,
    ActionType.BUILD_ROAD,
)
_PORT_BUILD_RANK = {t: i for i, t in enumerate(_PORT_BUILD_TYPES)}
_RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")
_ORE_I = _RES.index("ORE")
_WHEAT_I = _RES.index("WHEAT")
_SHEEP_I = _RES.index("SHEEP")
_WOOD_I = _RES.index("WOOD")
_BRICK_I = _RES.index("BRICK")
# When a city is legal, prefer it over these (not robber/discard/dev reveals).
_YIELD_TO_CITY = {
    ActionType.BUILD_SETTLEMENT,
    ActionType.BUILD_ROAD,
    ActionType.END_TURN,
    ActionType.MARITIME_TRADE,
    ActionType.OFFER_TRADE,
    ActionType.BUY_DEVELOPMENT_CARD,
    ActionType.ACCEPT_TRADE,
    ActionType.CONFIRM_TRADE,
}
# Human-ish embargo: anyone at 7+ public VP (late-game table freeze).
_EMBARGO_VP = 7
# Friendly accept would otherwise trade forever (refusals never fill OFFER_CAP).
# 1 completed deal/turn keeps table volume nearer human ~8–12/player.
_COMPLETE_CAP = 1


def _maritime_rate(action) -> int:
    """How many cards given in a MARITIME_TRADE (2/3 port, or 4 bank)."""
    return sum(1 for x in action.value[:4] if x is not None)


def _maritime_give_names(action) -> list[str]:
    return [str(r) for r in action.value[:4] if r is not None]


def _resources_touched(state, color) -> set[str]:
    """Resource types already produced by this seat's buildings."""
    from catanatron.models.enums import CITY, SETTLEMENT

    found: set[str] = set()
    nodes = list(state.buildings_by_color[color][SETTLEMENT]) + list(
        state.buildings_by_color[color][CITY]
    )
    for node in nodes:
        for t in state.board.map.adjacent_tiles.get(node, []):
            if t.resource is not None:
                found.add(str(t.resource))
    return found


def _missing_resources(state, color) -> set[str]:
    """Which of the five resources this seat still lacks on the board."""
    return {r for r in _RES if r not in _resources_touched(state, color)}


def _node_resource_names(state, node: int) -> set[str]:
    out: set[str] = set()
    for t in state.board.map.adjacent_tiles.get(node, []):
        if t.resource is not None:
            out.add(str(t.resource))
    return out


def _node_dots_quick(state, node: int) -> int:
    total = 0
    for t in state.board.map.adjacent_tiles.get(node, []):
        if t.number:
            total += 6 - abs(7 - int(t.number))
    return total


def _node_has_port(state, node: int) -> bool:
    for nodes in state.board.map.port_nodes.values():
        if int(node) in nodes:
            return True
    return False


# ---------------------------------------------------------------------------
# Post-setup expansion trial. Each rule is switched on only while a trial player
# decides after setup, so opening choices and approved bots are unchanged.
#   "city"  - city players score their first expansion with one combined value
#   "port"  - a surplus 2:1 port one road farther can win after paying a road cost
#   "chain" - close calls go to the road that extends our longest chain
# ---------------------------------------------------------------------------
_expand_rules: ContextVar[frozenset] = ContextVar("v89_expand_rules", default=frozenset())

_USEFUL_PIPS = 3  # pips of a resource that make it a meaningful source or surplus
_MISSING_BONUS = 0.5  # share of city-plan demand added for 5 pips of a missing resource
_FUEL_SLACK = 4  # ore/wheat pips one may exceed the other before extra pips are discounted
_EXTRA_ROAD_COST = 0.5  # share of a spot's value charged for each extra road
_CLOSE_CALL = 0.2  # spots within this share of the best value count as a close call


def _node_pips(state, node: int) -> dict:
    pips = {r: 0 for r in _RES}
    for t in state.board.map.adjacent_tiles.get(node, []):
        if t.resource is not None and t.number:
            pips[str(t.resource)] += 6 - abs(7 - int(t.number))
    return pips


def _city_oriented(state, color) -> bool:
    """We produce both ore and wheat, and together they are at least half our pips."""
    supply = _supply_pips(state, color)
    fuel = supply["ORE"] + supply["WHEAT"]
    return supply["ORE"] > 0 and supply["WHEAT"] > 0 and 2 * fuel >= sum(supply.values())


def _city_first_expand(state, color) -> bool:
    return "city" in _expand_rules.get() and _in_expand_first(state, color) and _city_oriented(state, color)


def _expand_spot_allowed(state, color, node: int) -> bool:
    """While a resource is missing: spots adding it or ports (plus ore/wheat for city players)."""
    missing = _missing_resources(state, color)
    if not missing or _node_resource_names(state, node) & missing or _node_has_port(state, node):
        return True
    if _city_first_expand(state, color):
        pips = _node_pips(state, node)
        return pips["ORE"] + pips["WHEAT"] >= _USEFUL_PIPS
    return False


def _city_first_expand_value(state, color, node: int) -> float:
    """City-plan value of a spot, with excess ore/wheat discounted and a missing-resource bonus."""
    demand = _CITY_PLAN_DEMAND
    value = _spot_value(state, color, node, demand=demand)
    supply = _supply_pips(state, color)
    pips = _node_pips(state, node)
    need = {r: demand[r] / (supply[r] + 1) for r in _RES}
    scarcest = max(need.values())
    for r, other in (("ORE", "WHEAT"), ("WHEAT", "ORE")):
        # Pips beyond what the partner resource can match are worth only their trade value.
        room = max(0, supply[other] + pips[other] + _FUEL_SLACK - supply[r])
        excess = max(0, pips[r] - room)
        trade_only = scarcest / _best_trade_rate(state, color, r)
        value -= excess * max(0.0, need[r] - trade_only)
    for r in _missing_resources(state, color):
        value += _MISSING_BONUS * demand[r] * min(pips[r], 5) / 5
    return value


def _expand_node_score(state, color, node: int, demand=None) -> tuple[int, float]:
    """Rank an expansion vertex: missing resources first, then its plan-weighted value.

    The value (``_spot_value``) weighs pips and any port by what our plan spends.
    """
    if _city_first_expand(state, color):
        return (0, _city_first_expand_value(state, color, node))
    missing = _missing_resources(state, color)
    return (
        len(_node_resource_names(state, node) & missing),
        _spot_value(state, color, node, demand=demand),
    )


def _num_buildings(state, color) -> int:
    from catanatron.models.enums import CITY, SETTLEMENT

    return len(state.buildings_by_color[color][SETTLEMENT]) + len(
        state.buildings_by_color[color][CITY]
    )


def _in_expand_first(state, color) -> bool:
    """True until the seat has placed its first midgame expansion settle."""
    return _num_buildings(state, color) <= 2


def _road_network_nodes(state, color) -> set[int]:
    nodes: set[int] = set()
    for edge, owner in state.board.roads.items():
        if owner == color:
            nodes.add(int(edge[0]))
            nodes.add(int(edge[1]))
    return nodes


def _expand_target_qualifies(state, color, node: int, demand=None) -> bool:
    """A first-expansion target: a missing resource, else a port or a node worth our weakest building.

    While any resource is missing, nodes that add one qualify — and so do port nodes
    (a strong port tile now, trade for the missing resource later). Otherwise a node
    qualifies if it has a port or its plan-weighted value (``_spot_value``) is at least
    that of our weakest building.
    """
    from catanatron.models.enums import CITY, SETTLEMENT

    missing = _missing_resources(state, color)
    if missing:
        return _expand_spot_allowed(state, color, node)
    if _node_has_port(state, node):
        return True
    owned = list(state.buildings_by_color[color][SETTLEMENT]) + list(
        state.buildings_by_color[color][CITY]
    )
    if not owned:
        return False
    demand = _plan_demand(state, color) if demand is None else demand
    weakest = min(_spot_value(state, color, n, demand, with_port=False) for n in owned)
    return _spot_value(state, color, node, demand, with_port=False) >= weakest


def _pending_expand_tips(state, color) -> list[int]:
    """Buildable empty nodes already on our roads that qualify as an expansion target.

    Generic "don't road past the first good tip": once the network touches such a
    spot, hold for that settle instead of extending further or spending its cards.
    """
    buildable = state.board.board_buildable_ids
    tips = [n for n in _road_network_nodes(state, color) if n in buildable]
    if not tips:
        return []
    demand = _plan_demand(state, color)
    return sorted(int(n) for n in tips if _expand_target_qualifies(state, color, n, demand))


def _best_expand_settle(state, color, playable_actions):
    """Best legal settlement for early expand (missing resources, then plan-weighted value).

    While any resource is still missing, settles that add a missing resource qualify,
    as do port settles — missing-resource settles still rank first.
    """
    missing = _missing_resources(state, color)
    settles = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
    if not settles:
        return None
    demand = _plan_demand(state, color)
    scored = []
    for a in settles:
        node = int(a.value)
        score = _expand_node_score(state, color, node, demand)
        if missing and not _expand_spot_allowed(state, color, node):
            continue
        scored.append((score, node, a))
    if not scored:
        return None
    scored.sort(key=lambda t: (tuple(-x for x in t[0]), t[1]))
    return scored[0][2]


def _road_expand_score(state, color, edge) -> float:
    """How well a road leads toward a strong *legal* settlement spot.

    Only empty spots that satisfy the distance rule count: the far endpoint itself
    (one road away, top tier) or one more open road beyond it (two roads away, lower
    tier — any one-road qualifying spot beats any two-road spot). While resources are
    missing, spots that add none score 0 unless they have a port.
    """
    from catanatron.models.board import STATIC_GRAPH
    from catanatron.models.enums import CITY, SETTLEMENT

    board = state.board
    network = _road_network_nodes(state, color) | set(
        state.buildings_by_color[color][SETTLEMENT]
    ) | set(state.buildings_by_color[color][CITY])
    buildable = set(board.board_buildable_ids)
    land = set(board.map.land_nodes)
    missing = _missing_resources(state, color)
    demand = None

    def _spot(node: int) -> float:
        nonlocal demand
        if node not in buildable:
            return 0
        if demand is None:
            demand = _plan_demand(state, color)
        miss, value = _expand_node_score(state, color, node, demand)
        if missing and not _expand_spot_allowed(state, color, node):
            return 0
        return miss * 1000 + value * 10 + 1

    def _spot1(node: int) -> float:
        """Score for a spot one road away: top tier, above any two-road spot."""
        s = _spot(node)
        return s + 10000 if s > 0 else s

    def _via(node: int, came_from: int) -> float:
        best = _spot1(node)
        if board.get_node_color(node) not in (None, color):
            return best
        for nb in STATIC_GRAPH.neighbors(node):
            if nb == came_from or nb not in land:
                continue
            if board.get_edge_color((node, nb)) not in (None, color):
                continue
            s = _spot(nb)
            if s > 0:
                best = max(best, s)
        return best

    a, b = int(edge[0]), int(edge[1])
    if a in network and b not in network:
        return _via(b, a)
    if b in network and a not in network:
        return _via(a, b)
    return max(_spot1(a), _spot1(b))


def _surplus_pips(state, color) -> dict:
    """Production of each resource beyond what our plans use (same reserve as ``_spot_value``)."""
    supply = _supply_pips(state, color)
    demand = _CITY_PLAN_DEMAND if _city_first_expand(state, color) else _plan_demand(state, color)
    overall = {r: demand[r] + _EXPAND_PLAN_DEMAND[r] + _CITY_PLAN_DEMAND[r] for r in _RES}
    total, total_demand = sum(supply.values()), sum(overall.values())
    return {r: max(0.0, supply[r] - total * overall[r] / total_demand) for r in _RES}


def _expand_routes(state, color, roads):
    """(roads needed, (missing, value), target, path, action) for spots one or two roads away."""
    from catanatron.models.board import STATIC_GRAPH
    from catanatron.models.enums import CITY, SETTLEMENT

    board = state.board
    network = _road_network_nodes(state, color) | set(
        state.buildings_by_color[color][SETTLEMENT]
    ) | set(state.buildings_by_color[color][CITY])
    buildable = set(board.board_buildable_ids)
    demand = _plan_demand(state, color)
    routes = []

    def add(target, path, action):
        if target in buildable and _expand_spot_allowed(state, color, target):
            routes.append((len(path), _expand_node_score(state, color, target, demand), target, path, action))

    for a in roads:
        x, y = (int(n) for n in a.value)
        if (x in network) == (y in network):
            continue
        src, via = (x, y) if x in network else (y, x)
        add(via, [(src, via)], a)
        if board.get_node_color(via) not in (None, color):
            continue
        for nb in STATIC_GRAPH.neighbors(via):
            if nb != src and board.get_edge_color((via, nb)) in (None, color):
                add(nb, [(src, via), (via, nb)], a)
    return routes


def _chain_length(state, color, extra=()) -> int:
    """Longest continuous road we would have after adding ``extra`` edges."""
    board = state.board
    adj = defaultdict(set)
    for (a, b), owner in board.roads.items():
        if owner == color:
            adj[a].add(b)
    for a, b in extra:
        adj[a].add(b)
        adj[b].add(a)
    used = set()

    def walk(u):
        best = 0
        for w in adj[u]:
            key = (u, w) if u < w else (w, u)
            if key in used:
                continue
            used.add(key)
            blocked = board.get_node_color(w) not in (None, color)
            best = max(best, 1 + (0 if blocked else walk(w)))
            used.remove(key)
        return best

    return max((walk(u) for u in list(adj)), default=0)


def _trial_road(state, color, roads, best):
    """Apply the port and chain trial rules to the approved choice ``best``."""
    rules = _expand_rules.get()
    if not rules & {"port", "chain"}:
        return best
    routes = _expand_routes(state, color, roads)
    if not routes:
        return best
    tier = min(r[0] for r in routes)
    pool = [r for r in routes if r[0] == tier]
    top = max(pool, key=lambda r: (r[1], -r[2]))
    chosen = best

    if "port" in rules and tier == 1:
        surplus = {r for r, s in _surplus_pips(state, color).items()
                   if s >= _USEFUL_PIPS and _best_trade_rate(state, color, r) > 2}
        far = [r for r in routes if r[0] == 2 and _node_port_resource(state, r[2])[1] in surplus]
        if far:
            cand = max(far, key=lambda r: (r[1], -r[2], tuple(sorted(r[4].value))))
            (miss, value), (near_miss, near_value) = cand[1], top[1]
            if miss >= near_miss and value * (1 - _EXTRA_ROAD_COST) > near_value:
                return cand[4]

    if "chain" in rules:
        gap = _longest_road_gap(state, color)
        if gap is not None and 0 < gap <= 4:
            close = [r for r in pool if r[1][0] == top[1][0] and r[1][1] >= top[1][1] * (1 - _CLOSE_CALL)]
            if len({r[2] for r in close}) > 1:
                now = _chain_length(state, color)
                lengths = [(_chain_length(state, color, r[3]), r) for r in close]
                length, cand = max(lengths, key=lambda t: (t[0], t[1][1], -t[1][2]))
                top_length = max(n for n, r in lengths if r[2] == top[2])
                if length > now and length > top_length:
                    chosen = cand[4]
    return chosen


def _best_road_toward_expand(state, color, playable_actions):
    """Best legal road toward a strong expand node (score > 0).

    If a missing-resource tip is already on our network, return None so we hold
    for that settle instead of sprawling past it.
    """
    if _pending_expand_tips(state, color):
        return None
    roads = [a for a in playable_actions if a.action_type == ActionType.BUILD_ROAD]
    if not roads:
        return None
    scored = [
        (_road_expand_score(state, color, a.value), tuple(sorted(a.value)), a)
        for a in roads
    ]
    scored.sort(key=lambda t: (-t[0], t[1]))
    if scored[0][0] <= 0:
        return None
    return _trial_road(state, color, roads, scored[0][2])


def _prefer_road_toward_expand(state, color, playable_actions, action):
    """Steer a BUILD_ROAD choice toward a stronger expand target when one exists."""
    if action is None or action.action_type != ActionType.BUILD_ROAD:
        return action
    best = _best_road_toward_expand(state, color, playable_actions)
    if best is None:
        return action
    chosen = _road_expand_score(state, color, action.value)
    best_score = _road_expand_score(state, color, best.value)
    if _expand_rules.get() & {"port", "chain"}:
        # Keep the net's road only if it is the trial's pick or ties it under the approved rule.
        token = _expand_rules.set(_expand_rules.get() - {"port", "chain"})
        try:
            plain = _best_road_toward_expand(state, color, playable_actions)
        finally:
            _expand_rules.reset(token)
        if plain is not None and tuple(sorted(plain.value)) != tuple(sorted(best.value)):
            return best
    if chosen >= best_score:
        return action
    return best


def _city_card_shortfall(state, color) -> int:
    """How many ore/wheat cards still needed for one city (3 ore + 2 wheat)."""
    hand = _hand_counts(state, color)
    return max(0, 3 - hand[_ORE_I]) + max(0, 2 - hand[_WHEAT_I])


def _city_one_card_short(state, color) -> str | None:
    """If exactly one ore or one wheat short of a city, return that resource name."""
    hand = _hand_counts(state, color)
    need_ore = max(0, 3 - hand[_ORE_I])
    need_wheat = max(0, 2 - hand[_WHEAT_I])
    if need_ore + need_wheat != 1:
        return None
    return "ORE" if need_ore == 1 else "WHEAT"


def _can_buy_dev_from_hand(state, color) -> bool:
    hand = _hand_counts(state, color)
    return (
        hand[_ORE_I] >= 1 and hand[_WHEAT_I] >= 1 and hand[_SHEEP_I] >= 1
    )


def _maritime_gets(action) -> str | None:
    got = action.value[4]
    return str(got) if got is not None else None


def _maritime_gives_only_junk(action) -> bool:
    """True if the trade spends only wood/brick/sheep (not ore/wheat)."""
    gives = set(_maritime_give_names(action))
    return bool(gives) and not (gives & {"ORE", "WHEAT"})


def _close_to_city_hand(state, color) -> bool:
    """Hand is one/two city cards away: (2W+1O) or (2O+1W), but not already a city."""
    hand = _hand_counts(state, color)
    ore, wheat = hand[_ORE_I], hand[_WHEAT_I]
    if ore >= 3 and wheat >= 2:
        return False
    return (wheat >= 2 and ore >= 1) or (ore >= 2 and wheat >= 1)


def _hand_has_ore_and_wheat(state, color) -> bool:
    """True if the seat holds at least one ore and one wheat card."""
    hand = _hand_counts(state, color)
    return hand[_ORE_I] >= 1 and hand[_WHEAT_I] >= 1


def _has_ore_wheat_production(state, color) -> bool:
    touched = _resources_touched(state, color)
    return "ORE" in touched and "WHEAT" in touched


def _owned_has_resource_port(state, color) -> bool:
    """True if any owned building sits on a 2:1 commodity port."""
    from catanatron.models.enums import CITY, SETTLEMENT

    owned = set(state.buildings_by_color[color][SETTLEMENT]) | set(
        state.buildings_by_color[color][CITY]
    )
    for resource, nodes in state.board.map.port_nodes.items():
        if resource is None:
            continue
        if owned & set(nodes):
            return True
    return False


def _port_city_engine(state, color) -> bool:
    """Complete-resource ore/wheat seat with a 2:1 port — city/dev midgame.

    Generic: no board-specific nodes. Requires post-expand, all five resources,
    ore+wheat production, a commodity port, an upgradable settlement, and the city
    plan (when expanding is the faster VP, the port feeds roads and settlements).
    """
    from catanatron.models.enums import SETTLEMENT

    if _in_expand_first(state, color):
        return False
    if not state.buildings_by_color[color][SETTLEMENT]:
        return False
    if _missing_resources(state, color):
        return False
    if not _has_ore_wheat_production(state, color):
        return False
    if not _owned_has_resource_port(state, color):
        return False
    return _city_plan(state, color)


def _engine_until_first_city(state, color) -> bool:
    from catanatron.models.enums import CITY

    return _port_city_engine(state, color) and not state.buildings_by_color[color][CITY]


def _production_per_round(state, color) -> list[float]:
    """Expected cards of each resource per full table round (robbed hex excluded)."""
    from catanatron.models.enums import CITY, SETTLEMENT

    prod = [0.0] * 5
    robber = state.board.map.tiles.get(state.board.robber_coordinate)
    rolls = len(state.colors)
    for kind, mult in ((SETTLEMENT, 1), (CITY, 2)):
        for n in state.buildings_by_color[color][kind]:
            for t in state.board.map.adjacent_tiles.get(n, []):
                if t.resource is None or not t.number or t is robber:
                    continue
                prod[_RES.index(str(t.resource))] += mult * (6 - abs(7 - int(t.number))) / 36 * rolls
    return prod


def _rounds_to_afford(state, color, recipe, prod=None, hand=None) -> float:
    """Expected rounds until ``recipe`` (5 counts) is payable, trading spares at our rates."""
    prod = _production_per_round(state, color) if prod is None else prod
    hand = _hand_counts(state, color) if hand is None else hand
    rates = [_best_trade_rate(state, color, r) for r in _RES]
    for step in range(0, 121):
        t = step / 4
        have = [hand[i] + prod[i] * t for i in range(5)]
        deficit = sum(max(0.0, recipe[i] - have[i]) for i in range(5))
        spare = sum(max(0.0, have[i] - recipe[i]) / rates[i] for i in range(5))
        if deficit <= spare + 1e-9:
            return t
    return float("inf")


def _roads_to_open_spot(state, color, max_roads: int = 3, qualifies=None) -> int | None:
    """Fewest new roads to reach a legal settlement spot (None if none within reach).

    ``qualifies(node)`` optionally restricts which spots count.
    """
    from catanatron.models.board import STATIC_GRAPH

    board = state.board
    ok = qualifies or (lambda _n: True)
    if any(ok(n) for n in board.buildable_node_ids(color)):
        return 0
    land = set(board.map.land_nodes)
    buildable = set(board.board_buildable_ids)
    frontier = {
        n for n in _road_network_nodes(state, color)
        if board.get_node_color(n) in (None, color)
    }
    seen = set(frontier)
    for d in range(1, max_roads + 1):
        nxt = set()
        for a in frontier:
            for b in STATIC_GRAPH.neighbors(a):
                if b not in land or b in seen:
                    continue
                if board.get_edge_color((a, b)) not in (None, color):
                    continue
                if b in buildable and ok(b):
                    return d
                if board.get_node_color(b) in (None, color):
                    nxt.add(b)
        seen |= nxt
        frontier = nxt
    return None


_EARLY_EXPAND_MAX_ROADS = 2


def _early_expand_target_roads(state, color) -> int | None:
    """Roads to the nearest qualifying first-expansion spot (None once expanded or out of reach)."""
    if not _in_expand_first(state, color):
        return None
    return _roads_to_open_spot(
        state, color, _EARLY_EXPAND_MAX_ROADS,
        qualifies=lambda n: _expand_target_qualifies(state, color, n),
    )


def _best_road_producer(state, color, prod=None) -> bool:
    """Our wood+brick production is at least every opponent's (a realistic road race)."""
    prod = _production_per_round(state, color) if prod is None else prod
    ours = prod[_WOOD_I] + prod[_BRICK_I]
    for c in state.colors:
        if c == color:
            continue
        p = _production_per_round(state, c)
        if p[_WOOD_I] + p[_BRICK_I] > ours:
            return False
    return True


def _longest_road_gap(state, color) -> int | None:
    """Roads still needed to take Longest Road (None if we hold it)."""
    from catanatron.state_functions import player_key

    ps = state.player_state
    k = player_key(state, color)
    if ps[f"{k}_HAS_ROAD"]:
        return None
    best_opp = max(
        ps[f"{player_key(state, c)}_LONGEST_ROAD_LENGTH"] for c in state.colors if c != color
    )
    return max(5, best_opp + 1) - ps[f"{k}_LONGEST_ROAD_LENGTH"]


def _city_plan(state, color) -> bool:
    """Choose cities over expansion when a city gives more VP per round.

    Generic: expected rounds to afford a city (1 VP) vs a settlement plus the roads to
    the nearest legal spot, from this seat's production, hand and trade rates. Those
    roads also count toward Longest Road (2 VP) when it is within reach (gap <= 4).

    Before the first expansion, a qualifying target (missing resource, port, or a
    node as strong as our weakest) within two roads always means expand.
    """
    from catanatron.models.enums import CITY, SETTLEMENT

    bc = state.buildings_by_color[color]
    if not bc[SETTLEMENT] or len(bc[CITY]) >= 4:
        return False
    if _early_expand_target_roads(state, color) is not None:
        return False
    prod = _production_per_round(state, color)
    hand = _hand_counts(state, color)
    city = [0, 0, 0, 0, 0]
    city[_ORE_I], city[_WHEAT_I] = 3, 2
    t_city = _rounds_to_afford(state, color, city, prod, hand)
    roads = _roads_to_open_spot(state, color) if len(bc[SETTLEMENT]) + len(bc[CITY]) < 9 else None
    if roads is None or len(bc[SETTLEMENT]) >= 5:
        return True
    settle = [0, 0, 0, 0, 0]
    for i in (_WOOD_I, _BRICK_I, _SHEEP_I, _WHEAT_I):
        settle[i] = 1
    settle[_WOOD_I] += roads
    settle[_BRICK_I] += roads
    t_settle = _rounds_to_afford(state, color, settle, prod, hand)
    vp_settle = 1.0
    gap = _longest_road_gap(state, color)
    if roads and gap is not None and 0 < gap <= 4 and _best_road_producer(state, color, prod):
        vp_settle += 2.0 * min(1.0, roads / gap)
    # +0.25 round: an affordable build still takes this turn.
    return 1.0 / (t_city + 0.25) >= vp_settle / (t_settle + 0.25)


def _hunting_first_city(state, color) -> bool:
    """Push hard for the first city after expand-first.

    Only when a city is our faster next VP (``_city_plan``). Port-city engine seats
    then hunt even with an empty hand; others when ore+wheat are already in hand.
    """
    from catanatron.models.enums import CITY, SETTLEMENT

    if _in_expand_first(state, color):
        return False
    if state.buildings_by_color[color][CITY]:
        return False
    if not state.buildings_by_color[color][SETTLEMENT]:
        return False
    if not _city_plan(state, color):
        return False
    if _port_city_engine(state, color):
        return True
    return _hand_has_ore_and_wheat(state, color)


def _protecting_city_fuel(state, color) -> bool:
    """Save ore/wheat for cities after expand-first ends.

    - Expand-first, or expansion is our faster next VP: off.
    - First-city hunt (engine or ore+wheat in hand): on.
    - Else: only when the hand is already close (2W+1O or 2O+1W).
    """
    from catanatron.models.enums import SETTLEMENT

    if _in_expand_first(state, color):
        return False
    if not state.buildings_by_color[color][SETTLEMENT]:
        return False
    if not _city_plan(state, color):
        return False
    if _hunting_first_city(state, color):
        return True
    return _close_to_city_hand(state, color)


def _best_trade_rate(state, color, resource: str) -> int:
    """Cards of ``resource`` we pay per card at our best maritime rate (2, 3 or 4)."""
    ports = state.board.get_player_port_resources(color)
    if resource in ports:
        return 2
    if None in ports:
        return 3
    return 4


def _effective_city_shortfall(state, color, counts=None) -> int:
    """Cards still missing for one city, counting spare ore/wheat as convertible.

    Spare ore above the 3 a city needs can become wheat at our own best rate
    (and spare wheat above 2 can become ore), so 5 ore + 0 wheat on a 2:1 ore
    port is 1 short, not 2.
    """
    counts = _hand_counts(state, color) if counts is None else counts
    ore, wheat = counts[_ORE_I], counts[_WHEAT_I]
    ore_short, wheat_short = max(0, 3 - ore), max(0, 2 - wheat)
    ore_spare, wheat_spare = max(0, ore - 3), max(0, wheat - 2)
    wheat_short -= min(wheat_short, ore_spare // _best_trade_rate(state, color, "ORE"))
    ore_short -= min(ore_short, wheat_spare // _best_trade_rate(state, color, "WHEAT"))
    return ore_short + wheat_short


def _trade_raises_city_shortfall(state, color, give, get) -> bool:
    """True if giving ``give`` and getting ``get`` (5-vectors) leaves us further from a city."""
    hand = _hand_counts(state, color)
    after = [hand[i] - int(give[i]) + int(get[i]) for i in range(5)]
    if any(x < 0 for x in after):
        return True
    return _effective_city_shortfall(state, color, after) > _effective_city_shortfall(
        state, color, hand
    )


def _early_ore_buy(state, color, action) -> bool:
    """Before the first expansion, a port/bank trade that buys ore without making a city
    affordable now (and without a discard risk). Expansion needs roads and a settlement."""
    from catanatron.models.enums import SETTLEMENT

    if action.action_type != ActionType.MARITIME_TRADE or _maritime_gets(action) != "ORE":
        return False
    if not _in_expand_first(state, color) or _discard_risky(state, color):
        return False
    give, get = _maritime_vectors(action)
    hand = _hand_counts(state, color)
    after = [hand[i] - give[i] + get[i] for i in range(5)]
    city_now = bool(state.buildings_by_color[color][SETTLEMENT]) and (
        after[_ORE_I] >= 3 and after[_WHEAT_I] >= 2
    )
    return not city_now


def _maritime_vectors(action) -> tuple[list[int], list[int]]:
    give = [0] * 5
    for r in _maritime_give_names(action):
        give[_RES.index(r)] += 1
    get = [0] * 5
    got = _maritime_gets(action)
    if got is not None:
        get[_RES.index(got)] += 1
    return give, get


def _maritime_spends_needed_city_fuel(action, state, color) -> bool:
    """True if this maritime trade moves us further from a city (spends the ore/wheat reserve)."""
    give, get = _maritime_vectors(action)
    return _trade_raises_city_shortfall(state, color, give, get)


def _offer_gives_needed_city_fuel(action, state, color) -> bool:
    """True if our OFFER_TRADE (if accepted) would move us further from a city."""
    return _trade_raises_city_shortfall(
        state, color, action.value[0:5], action.value[5:10]
    )


# What each plan spends, per resource (city plan: cities + devs; expand plan: a settlement
# plus the road to reach it). A Longest Road race adds another road.
_CITY_PLAN_DEMAND = {"ORE": 4, "WHEAT": 4, "SHEEP": 2, "WOOD": 1, "BRICK": 1}
_EXPAND_PLAN_DEMAND = {"WOOD": 2, "BRICK": 2, "SHEEP": 1, "WHEAT": 1, "ORE": 0.25}
_ROAD_RACE_EXTRA = {"WOOD": 1, "BRICK": 1}


def _in_road_race(state, color) -> bool:
    """Longest Road is within reach (gap <= 4) and we out-produce every opponent in wood+brick."""
    gap = _longest_road_gap(state, color)
    return gap is not None and 0 < gap <= 4 and _best_road_producer(state, color)


def _plan_demand(state, color) -> dict:
    """Per-resource demand of our plan. Before the first expansion we judge spots as expansions."""
    # Cached on the state itself: an id()-keyed module cache returns stale plans once a freed
    # state's address is reused by the next playout.
    cache = state.__dict__.setdefault("_plan_demand_cache", {})
    key = (id(state), len(state.action_records), color)
    hit = cache.get(key)
    if hit is not None:
        return hit
    if not _in_expand_first(state, color) and _city_plan(state, color):
        demand = _CITY_PLAN_DEMAND
    else:
        demand = dict(_EXPAND_PLAN_DEMAND)
        if _in_road_race(state, color):
            for r, extra in _ROAD_RACE_EXTRA.items():
                demand[r] += extra
    if len(cache) > 64:
        cache.clear()
    cache[key] = demand
    return demand


def _supply_pips(state, color) -> dict:
    from catanatron.models.enums import CITY, SETTLEMENT

    supply = {r: 0 for r in _RES}
    for kind, mult in ((SETTLEMENT, 1), (CITY, 2)):
        for n in state.buildings_by_color[color][kind]:
            for t in state.board.map.adjacent_tiles.get(n, []):
                if t.resource is not None and t.number:
                    supply[str(t.resource)] += mult * (6 - abs(7 - int(t.number)))
    return supply


def _node_port_resource(state, node: int):
    """(True, resource or None for 3:1) if the node is on a port, else (False, None)."""
    for resource, nodes in state.board.map.port_nodes.items():
        if int(node) in nodes:
            return True, (str(resource) if resource is not None else None)
    return False, None


# Enabled only while the trial player makes a decision; approved bots keep the old rules.
_trial_strategy = ContextVar("v89_trial_strategy", default=False)


def _spot_value(state, color, node: int, demand=None, with_port: bool = True) -> float:
    """Plan-weighted value of building on ``node``: its pips plus any port gain.

    Weight per pip = plan demand / (our pips of that resource + 1), at least our scarcest
    need / our trade rate for it (tradeable surplus becomes any card). A port is worth the
    extra cards it lets us convert from our current production at the better rate.
    """
    demand = _plan_demand(state, color) if demand is None else demand
    supply = _supply_pips(state, color)
    need = {r: demand[r] / (supply[r] + 1) for r in _RES}
    scarcest = max(need.values())
    rates = {r: _best_trade_rate(state, color, r) for r in _RES}
    value = 0.0
    for t in state.board.map.adjacent_tiles.get(node, []):
        if t.resource is not None and t.number:
            r = str(t.resource)
            value += (6 - abs(7 - int(t.number))) * max(need[r], scarcest / rates[r])
    if with_port:
        on_port, port_res = _node_port_resource(state, node)
        if on_port:
            tradeable = dict(supply)
            if _trial_strategy.get():
                # Include the new settlement's production. A port lasts for the rest of
                # the game, so reserve production for the current plan and for both
                # expansion and cities; only the surplus counts as tradeable.
                for t in state.board.map.adjacent_tiles.get(node, []):
                    if t.resource is not None and t.number:
                        tradeable[str(t.resource)] += 6 - abs(7 - int(t.number))
                overall = {
                    r: demand[r] + _EXPAND_PLAN_DEMAND[r] + _CITY_PLAN_DEMAND[r]
                    for r in _RES
                }
                total = sum(tradeable.values())
                total_demand = sum(overall.values()) or 1
                tradeable = {
                    r: max(0.0, tradeable[r] - total * overall[r] / total_demand)
                    for r in _RES
                }
            for r in _RES:
                new_rate = min(rates[r], 2 if port_res == r else 3 if port_res is None else 4)
                value += tradeable[r] * scarcest * (1 / new_rate - 1 / rates[r])
    return value


def _city_node_value(state, color, node: int) -> float:
    """How much upgrading ``node`` helps: its pips weighted by what our current plan spends."""
    demand = _CITY_PLAN_DEMAND if _city_plan(state, color) else _EXPAND_PLAN_DEMAND
    value = _spot_value(state, color, node, demand=demand, with_port=False)
    if _trial_strategy.get():
        # A produced card can be used directly or traded. Taking only the larger of the
        # two hides differences in direct usefulness whenever trading dominates, so add
        # half of the smaller one. Applies to every resource under either plan.
        supply = _supply_pips(state, color)
        need = {r: demand[r] / (supply[r] + 1) for r in _RES}
        scarcest = max(need.values())
        for t in state.board.map.adjacent_tiles.get(node, []):
            if t.resource is not None and t.number:
                r = str(t.resource)
                trade = scarcest / _best_trade_rate(state, color, r)
                value += 0.5 * (6 - abs(7 - int(t.number))) * min(need[r], trade)
    return value


_CITY_CLOSE = 0.10  # city spots within this share of the best score count as equal


def _best_city_action(state, color, cities):
    """Pick which settlement to upgrade (best ``_city_node_value``), not just the lowest id.

    Shared strategy: among spots that score close to the best, upgrade the one that leaves
    our biggest resource pile smallest, then the one with more pips.
    """
    values = {a: _city_node_value(state, color, int(a.value)) for a in cities}
    if not _trial_strategy.get():
        return max(cities, key=lambda a: (values[a], -int(a.value)))
    floor = max(values.values()) * (1 - _CITY_CLOSE)
    supply = _supply_pips(state, color)

    def spread(a):
        extra = _node_pips(state, int(a.value))
        pile = max(supply[r] + extra[r] for r in _RES)
        return (-pile, sum(extra.values()), values[a], -int(a.value))

    return max((a for a in cities if values[a] >= floor), key=spread)


def _can_still_offer(state) -> bool:
    """True if domestic offer search still has budget this turn."""
    if getattr(state, "completed_trades_turn", 0) >= _COMPLETE_CAP:
        return False
    spent = getattr(state, "spent_offers", ())
    return len(spent) < OFFER_CAP


def _offer_legal_now(state, playable_actions) -> bool:
    """False during road-building / pre-roll forced roads (OFFER_TRADE is rejected)."""
    if state.current_prompt != ActionPrompt.PLAY_TURN:
        return False
    if getattr(state, "is_road_building", False):
        return False
    # Free-road / card follow-ups only expose BUILD_ROAD — no END_TURN yet.
    if not any(a.action_type == ActionType.END_TURN for a in playable_actions):
        return False
    from catanatron.state_functions import player_has_rolled

    return bool(player_has_rolled(state, state.current_color()))


def _synth_city_chase_offer(state, color, need: str):
    """Invent a 1:1 junk→need offer (Catanatron playable_actions never includes offers)."""
    if not _can_still_offer(state):
        return None
    hand = _hand_counts(state, color)
    need_i = _RES.index(need)
    # Prefer giving wood/brick/sheep; then surplus of the other city fuel.
    give_order = [_WOOD_I, _BRICK_I, _SHEEP_I]
    if need == "ORE":
        # Keep 2 wheat for the city; extras are fair trade bait.
        if hand[_WHEAT_I] > 2:
            give_order.append(_WHEAT_I)
    else:
        if hand[_ORE_I] > 3:
            give_order.append(_ORE_I)
    for give_i in give_order:
        if hand[give_i] <= 0:
            continue
        giving = [0] * 5
        asking = [0] * 5
        giving[give_i] = 1
        asking[need_i] = 1
        return Action(color, ActionType.OFFER_TRADE, tuple(giving + asking))
    return None


def _public_vp(state, color) -> int:
    from catanatron.state_functions import player_key

    return int(state.player_state[f"{player_key(state, color)}_VICTORY_POINTS"])


def _tile_pip_dots(tile) -> int:
    n = getattr(tile, "number", None)
    return (6 - abs(7 - int(n))) if n else 0


def _colors_on_tile(state, coord) -> set:
    tile = state.board.map.tiles.get(coord)
    if tile is None or not getattr(tile, "nodes", None):
        return set()
    out = set()
    for node in tile.nodes.values():
        b = state.board.buildings.get(node)
        if b is not None:
            out.add(b[0])
    return out


# Robber resource weights by phase: early game blocks expansion (wood/brick/wheat),
# late game blocks cities/devs (ore/wheat). Late = leader at _ROBBER_LATE_VP+ public VP.
_ROBBER_WEIGHTS_EARLY = {"WOOD": 1.5, "BRICK": 1.5, "WHEAT": 1.2, "SHEEP": 1.0, "ORE": 0.8}
_ROBBER_WEIGHTS_LATE = {"ORE": 1.5, "WHEAT": 1.5, "SHEEP": 1.0, "WOOD": 0.8, "BRICK": 0.8}
_ROBBER_LATE_VP = 5


def _rob_highest_vp_action(state, color, playable_actions):
    """Human robber: never on our own hex; hit the leader; block the most weighted production.

    Hex value = pips x phase resource weight x opponent buildings on it (city = 2), so a hex
    shared by several opponents scores higher. Steal from the leader when possible.
    """
    from catanatron.models.enums import CITY

    robs = [a for a in playable_actions if a.action_type == ActionType.MOVE_ROBBER]
    if not robs:
        return None
    opps = [c for c in state.colors if c != color]
    if not opps:
        return robs[0]
    top_vp = max(_public_vp(state, c) for c in opps)
    leaders = {c for c in opps if _public_vp(state, c) == top_vp}
    weights = _ROBBER_WEIGHTS_LATE if top_vp >= _ROBBER_LATE_VP else _ROBBER_WEIGHTS_EARLY

    best = None
    best_key = None
    for a in robs:
        coord, victim = a.value[0], a.value[1]
        tile = state.board.map.tiles.get(coord)
        own = False
        leader_on = False
        opp_weight = 0
        for node in getattr(tile, "nodes", {}).values():
            b = state.board.buildings.get(node)
            if b is None:
                continue
            if b[0] == color:
                own = True
                continue
            opp_weight += 2 if b[1] == CITY else 1
            leader_on = leader_on or b[0] in leaders
        res = getattr(tile, "resource", None)
        block = _tile_pip_dots(tile) * weights.get(str(res), 0.0) * opp_weight if res else 0.0
        key = (
            0 if own else 1,
            1 if leader_on else 0,
            block,
            1 if victim in leaders else 0,
            _hand_size(state, victim) if victim is not None else -1,
        )
        if best is None or key > best_key:
            best, best_key = a, key
    return best


# Expected cards lost to a 7 before our next turn above which we spend instead of holding.
_DISCARD_RISK_CARDS = 1.0


def _expected_discard_loss(state, color, hand_n: int | None = None) -> float:
    """Expected cards we lose to a 7 between ending our turn and acting again.

    Exact over the next rolls (each opponent's, then ours): a 7 with more than 7 cards
    costs half the hand; any other roll adds our production (robbed hex excluded).
    """
    from catanatron.models.enums import CITY, SETTLEMENT

    hand_n = _hand_size(state, color) if hand_n is None else hand_n
    gain = {s: 0 for s in range(2, 13)}
    robber = state.board.robber_coordinate
    for kind, mult in ((SETTLEMENT, 1), (CITY, 2)):
        for n in state.buildings_by_color[color][kind]:
            for t in state.board.map.adjacent_tiles.get(n, []):
                if t.number and state.board.map.tiles.get(robber) is not t:
                    gain[int(t.number)] += mult
    dist = {hand_n: 1.0}
    loss = 0.0
    for _ in range(len(state.colors)):
        nxt: dict[int, float] = {}
        for h, p in dist.items():
            for s in range(2, 13):
                ps = p * (6 - abs(7 - s)) / 36
                if s == 7:
                    if h > 7:
                        loss += ps * (h // 2)
                        h2 = h - h // 2
                    else:
                        h2 = h
                else:
                    h2 = min(h + gain[s], 30)
                nxt[h2] = nxt.get(h2, 0.0) + ps
        dist = nxt
    return loss


def _discard_risky(state, color) -> bool:
    return _hand_size(state, color) > 7 or _expected_discard_loss(state, color) >= _DISCARD_RISK_CARDS


def _settle_shortfall(counts) -> int:
    return sum(max(0, 1 - counts[_RES.index(r)]) for r in ("WOOD", "BRICK", "SHEEP", "WHEAT"))


def _unfair_accept(state, color, trade) -> bool:
    """Accepting this offer moves us further from our nearest build, or overpays without a
    reason. Paying one extra card is fine only if the cards we give are surplus (our
    nearest build doesn't need them) and what we get leaves that build at most one card away."""
    give, get = trade[5:10], trade[0:5]
    hand = _hand_counts(state, color)
    after = [hand[i] - int(give[i]) + int(get[i]) for i in range(5)]
    if any(x < 0 for x in after):
        return True
    now = _build_distance(state, color, hand)
    then = _build_distance(state, color, after)
    if then > now:
        return True
    extra = sum(int(x) for x in give) - sum(int(x) for x in get)
    if extra <= 0:
        return False
    if extra > 1:
        return True
    given_only = [hand[i] - int(give[i]) for i in range(5)]
    surplus = _build_distance(state, color, given_only) == now
    return not (surplus and then < now and then <= 1)


def _greedy_offer(action) -> bool:
    """Our offer asks for more cards than it gives (every bot refuses these)."""
    if action.action_type != ActionType.OFFER_TRADE:
        return False
    v = action.value
    return sum(int(x) for x in v[0:5]) < sum(int(x) for x in v[5:10])


def _build_chase_offer(state, color):
    """One card from our nearest build: offer a spare card 1:1 for exactly that card.

    After a 1:1 for that card was refused this turn, one 2-for-1 from spare cards.
    The cards we give must not be needed for that build (same test as ``_unfair_accept``).
    """
    if not _can_still_offer(state) or _is_embargoed(state, color):
        return None
    hand = _hand_counts(state, color)
    if _build_distance(state, color, hand) != 1:
        return None
    spent = {tuple(int(x) for x in t[:10]) for t in getattr(state, "spent_offers", ()) or ()}

    def completes(give: list[int], need_i: int) -> bool:
        after = [hand[i] - give[i] for i in range(5)]
        if min(after) < 0:
            return False
        after[need_i] += 1
        return _build_distance(state, color, after) == 0

    def offer(give: list[int], need_i: int):
        ask = [0] * 5
        ask[need_i] = 1
        return tuple(give + ask)

    for need_i in range(5):
        if not completes([0] * 5, need_i):
            continue
        by_count = sorted((i for i in range(5) if i != need_i and hand[i] > 0), key=lambda i: -hand[i])
        for i in by_count:
            give = [0] * 5
            give[i] = 1
            o = offer(give, need_i)
            if completes(give, need_i) and o not in spent:
                return Action(color, ActionType.OFFER_TRADE, o)
        refused_one = any(sum(t[0:5]) == 1 and t[5 + need_i] == 1 and sum(t[5:10]) == 1 for t in spent)
        tried_two = any(sum(t[0:5]) == 2 and t[5 + need_i] == 1 and sum(t[5:10]) == 1 for t in spent)
        if not refused_one or tried_two:
            continue
        for a in by_count:
            for b in by_count:
                if b < a:
                    continue
                give = [0] * 5
                give[a] += 1
                give[b] += 1
                if completes(give, need_i):
                    return Action(color, ActionType.OFFER_TRADE, offer(give, need_i))
    return None


def _settle_spot_ready(state, color) -> bool:
    """A legal settlement spot is already on our road network."""
    return bool(state.board.buildable_node_ids(color))


def _build_distance(state, color, counts) -> int:
    """Cards missing for our nearest build: a city (if we own a settlement) or a
    settlement plus the roads to the nearest legal spot (up to two roads away).
    99 if neither is possible."""
    from catanatron.models.enums import SETTLEMENT

    best = 99
    if state.buildings_by_color[color][SETTLEMENT]:
        best = max(0, 3 - counts[_ORE_I]) + max(0, 2 - counts[_WHEAT_I])
    roads = 0 if _settle_spot_ready(state, color) else _roads_to_open_spot(state, color, max_roads=2)
    if roads is not None:
        settle = _settle_shortfall(counts) - max(0, 1 - counts[_WOOD_I]) - max(0, 1 - counts[_BRICK_I])
        settle += max(0, 1 + roads - counts[_WOOD_I]) + max(0, 1 + roads - counts[_BRICK_I])
        best = min(best, settle)
    return best


def _spend_down_trade(state, color, playable_actions):
    """Cheapest port/bank trade that brings our nearest build closer (None if none)."""
    hand = _hand_counts(state, color)
    now = _build_distance(state, color, hand)
    if now >= 99:
        return None
    best = None
    for a in playable_actions:
        if a.action_type != ActionType.MARITIME_TRADE:
            continue
        give, get = _maritime_vectors(a)
        after = [hand[i] - give[i] + get[i] for i in range(5)]
        if min(after) < 0 or _build_distance(state, color, after) >= now:
            continue
        key = (sum(give), tuple(-x for x in give))
        if best is None or key < best[0]:
            best = (key, a)
    return best[1] if best else None


def _spend_down_action(state, color, playable_actions):
    """What to do instead of ending the turn when holding risks a discard.

    Order: city > settlement > port trade toward the nearest build > dev card (unless
    it breaks a build one card away) > road toward an expand spot > any road.
    Same for every seat.
    """
    by_type = defaultdict(list)
    for a in playable_actions:
        by_type[a.action_type].append(a)
    if by_type[ActionType.BUILD_CITY]:
        return _best_city_action(state, color, by_type[ActionType.BUILD_CITY])
    if by_type[ActionType.BUILD_SETTLEMENT]:
        return _best_expand_settle(state, color, playable_actions) or by_type[
            ActionType.BUILD_SETTLEMENT
        ][0]
    trade = _spend_down_trade(state, color, playable_actions)
    if trade is not None:
        return trade
    if by_type[ActionType.BUY_DEVELOPMENT_CARD] and not _dev_breaks_near_build(state, color):
        return by_type[ActionType.BUY_DEVELOPMENT_CARD][0]
    roads = by_type[ActionType.BUILD_ROAD]
    return _best_road_toward_expand(state, color, playable_actions) or (
        roads[0] if roads else None
    )


def _dev_is_spare(state, color) -> bool:
    """No build is within one card, and paying sheep + wheat + ore doesn't move the
    nearest build further away."""
    hand = _hand_counts(state, color)
    if min(hand[_SHEEP_I], hand[_WHEAT_I], hand[_ORE_I]) < 1:
        return False
    now = _build_distance(state, color, hand)
    if now <= 1:
        return False
    after = list(hand)
    for i in (_SHEEP_I, _WHEAT_I, _ORE_I):
        after[i] -= 1
    return _build_distance(state, color, after) <= now


def _dev_breaks_near_build(state, color) -> bool:
    """Buying a dev now would spend the last cards of a build that is one card away.

    Builds considered: a city (any settlement to upgrade) and a settlement (spot already
    reachable). Generic: whichever is close gets priority over the dev.
    """
    from catanatron.models.enums import SETTLEMENT

    hand = _hand_counts(state, color)
    after = list(hand)
    for i in (_ORE_I, _WHEAT_I, _SHEEP_I):
        after[i] -= 1
    if state.buildings_by_color[color][SETTLEMENT]:
        now = _effective_city_shortfall(state, color, hand)
        if now <= 1 and _effective_city_shortfall(state, color, after) > now:
            return True
    if _settle_spot_ready(state, color):
        now = _settle_shortfall(hand)
        if now <= 1 and _settle_shortfall(after) > now:
            return True
    return False


def _hand_size(state, color) -> int:
    from catanatron.state_functions import player_key

    k = player_key(state, color)
    return sum(int(state.player_state[f"{k}_{r}_IN_HAND"]) for r in _RES)


def _is_embargoed(state, color) -> bool:
    """True if others should refuse player trades with this seat (7+ public VP)."""
    return _public_vp(state, color) >= _EMBARGO_VP


def _offeror_color(state):
    """Color who opened the current domestic offer (stored as turn index)."""
    idx = state.current_trade[10]
    return state.colors[idx]


def _hand_counts(state, color) -> list[int]:
    from catanatron.state_functions import player_key

    k = player_key(state, color)
    return [int(state.player_state[f"{k}_{r}_IN_HAND"]) for r in _RES]


def _helpful_accept(state, color) -> bool:
    """True if the open offer dumps our surplus for a resource we are short on."""
    # current_trade[0:5] = offeror gives (= we get); [5:10] = offeror wants (= we give).
    trade = state.current_trade
    hand = _hand_counts(state, color)
    gets = trade[0:5]
    gives = trade[5:10]
    if any(hand[i] < int(gives[i]) for i in range(5)):
        return False
    short_gain = any(int(gets[i]) > 0 and hand[i] <= 1 for i in range(5))
    surplus_give = any(int(gives[i]) > 0 and hand[i] >= 3 for i in range(5))
    return short_gain and surplus_give


class V89Player(Player):
    """v89w with trade search (vnets3w40c2x by default)."""

    LABEL = "v89w"
    # Subclasses can override for quieter / louder domestic search.
    trade_k = TRADE_K
    offer_any = OFFER_ANY
    offer_top = OFFER_TOP
    offer_cap = OFFER_CAP

    def decide(self, game, playable_actions):
        _install()
        import rust_bridge as rb

        if not hasattr(game.state, "spent_offers"):
            game.state.spent_offers = ()
        rs, ctx = rb.rust_state(game)
        canon = rs.decide_vnet_trades(
            value_net(),
            rb.layout(ctx),
            DEPTH,
            self.trade_k,
            self.offer_any,
            self.offer_top,
            self.offer_cap,
            0,
        )
        if canon is None:
            # Forced / empty: take the first non-offer action if any.
            kept = [a for a in playable_actions if a.action_type.name != "OFFER_TRADE"]
            return (kept or list(playable_actions))[0]
        return rb.uncanon(canon, self.color, ctx, list(game.state.colors), state=game.state)


class V89HumanTradePlayer(V89Player):
    """v89w + human-ish trading only (no expand/city PortBuild script).

    Shared by non-Orange seats in playouts. Orange uses ``V89PortBuildPlayer``.
    """

    LABEL = "v89w-human-trade"
    forced_trades = 0
    forced_by_rate = {2: 0, 3: 0}
    embargo_rejects = 0
    bank_to_port = 0
    blocked_4to1 = 0
    suppressed_offers = 0
    friendly_accepts = 0
    friendly_confirms = 0
    robber_highest_vp = 0
    city_fuel_rejects = 0
    unfair_rejects = 0
    build_chase_offers = 0
    greedy_offer_drops = 0
    fair_swap_accepts = 0
    spend_downs: dict = defaultdict(int)

    def decide(self, game, playable_actions):
        rob = _rob_highest_vp_action(game.state, self.color, playable_actions)
        if rob is not None:
            V89HumanTradePlayer.robber_highest_vp += 1
            return rob

        embargo = self._embargo_reply(game, playable_actions)
        if embargo is not None:
            V89HumanTradePlayer.embargo_rejects += 1
            return embargo

        friendly = self._friendly_domestic(game, playable_actions)
        if friendly is not None:
            return friendly

        chase = self._chase_build_offer(game, playable_actions)
        if chase is not None:
            return chase

        pick = self._prefer_port_maritime(game, playable_actions)
        if pick is not None:
            self._count_forced(pick)
            return pick

        self._stop_offers_after_completes(game)
        action = self._net_decide(game, playable_actions)
        action = self._rewrite_bank_to_port(game, playable_actions, action)
        action = self._suppress_offer(game, playable_actions, action)
        action = self._embargo_filter_decision(game, playable_actions, action)
        return self._spend_down_if_risky(game, playable_actions, action)

    def _chase_build_offer(self, game, playable_actions):
        if not _offer_legal_now(game.state, playable_actions):
            return None
        offer = _build_chase_offer(game.state, self.color)
        if offer is not None:
            V89HumanTradePlayer.build_chase_offers += 1
        return offer

    def _net_decide(self, game, playable_actions):
        """Value-net pick; an offer asking more than it gives is marked spent and re-asked."""
        action = V89Player.decide(self, game, playable_actions)
        for _ in range(OFFER_CAP):
            if not _greedy_offer(action):
                return action
            V89HumanTradePlayer.greedy_offer_drops += 1
            state = game.state
            state.spent_offers = (*getattr(state, "spent_offers", ()), tuple(int(x) for x in action.value[:10]))
            action = V89Player.decide(self, game, playable_actions)
        if _greedy_offer(action):
            kept = [a for a in playable_actions if a.action_type != ActionType.OFFER_TRADE]
            end = next((a for a in kept if a.action_type == ActionType.END_TURN), None)
            return end or (kept or list(playable_actions))[0]
        return action

    def _spend_down_if_risky(self, game, playable_actions, action):
        """Ending the turn with a likely discard (expected loss >= 1 card): spend instead."""
        if action.action_type != ActionType.END_TURN:
            return action
        if game.state.current_prompt != ActionPrompt.PLAY_TURN:
            return action
        if not _discard_risky(game.state, self.color):
            return action
        pick = _spend_down_action(game.state, self.color, playable_actions)
        if pick is None:
            return action
        V89HumanTradePlayer.spend_downs[pick.action_type.name] += 1
        return pick

    def _stop_offers_after_completes(self, game) -> None:
        spent = getattr(game.state, "spent_offers", ()) or ()
        if getattr(game.state, "completed_trades_turn", 0) < _COMPLETE_CAP:
            return
        if len(spent) >= OFFER_CAP:
            return
        pad = OFFER_CAP - len(spent)
        # Dummy keys — only the length matters for offer_cap.
        game.state.spent_offers = (*spent, *((0,) * 10 for _ in range(pad)))

    def _friendly_domestic(self, game, playable_actions):
        """Accept helpful or fair 1:1 non-embargoed offers; leave the rest (and confirm) to the net."""
        types = {a.action_type for a in playable_actions}
        if ActionType.ACCEPT_TRADE in types and ActionType.REJECT_TRADE in types:
            offeror = _offeror_color(game.state)
            if _is_embargoed(game.state, offeror):
                return None
            trade = game.state.current_trade
            hand = _hand_counts(game.state, self.color)
            we_give = trade[5:10]
            we_get = trade[0:5]
            if any(hand[i] < int(we_give[i]) for i in range(5)):
                return None
            if _unfair_accept(game.state, self.color, trade):
                return None

            # One ore/wheat short of a city: accept if the offer supplies that card.
            need = _city_one_card_short(game.state, self.color)
            one_short_hit = False
            if need is not None and (
                _hunting_first_city(game.state, self.color)
                or _protecting_city_fuel(game.state, self.color)
            ):
                need_i = _RES.index(need)
                one_short_hit = int(we_get[need_i]) > 0

            # Fair 1:1 swap: `_unfair_accept` above already guarantees this does not move
            # us further from our nearest build, so accept even if the net/helpful test
            # would refuse. (City-fuel protection below can still veto it.)
            fair_swap = sum(int(x) for x in we_give) == 1 and sum(int(x) for x in we_get) == 1
            if fair_swap and _trial_strategy.get():
                # Auto-accept a 1:1 swap only when it brings us closer to a build.
                # A city that is one card away remains worth completing under any plan.
                from catanatron.models.enums import CITY, SETTLEMENT

                state = game.state
                after = [hand[i] - int(we_give[i]) + int(we_get[i]) for i in range(5)]
                improves = _build_distance(state, self.color, after) < _build_distance(
                    state, self.color, hand
                )
                bc = state.buildings_by_color[self.color]
                completes_city = (
                    bool(bc[SETTLEMENT])
                    and len(bc[CITY]) < 4
                    and _city_card_shortfall(state, self.color) == 1
                    and after[_ORE_I] >= 3
                    and after[_WHEAT_I] >= 2
                )
                if not improves and not completes_city:
                    return None
            if not one_short_hit and not fair_swap and not _helpful_accept(game.state, self.color):
                return None

            # While saving for a city, never accept a deal that leaves us further from it.
            if _protecting_city_fuel(game.state, self.color) and _trade_raises_city_shortfall(
                game.state, self.color, we_give, we_get
            ):
                return None
            V89HumanTradePlayer.friendly_accepts += 1
            if fair_swap and not one_short_hit and not _helpful_accept(game.state, self.color):
                V89HumanTradePlayer.fair_swap_accepts += 1
            return next(
                a for a in playable_actions if a.action_type == ActionType.ACCEPT_TRADE
            )
        return None

    def _count_forced(self, pick) -> None:
        V89HumanTradePlayer.forced_trades += 1
        rate = _maritime_rate(pick)
        V89HumanTradePlayer.forced_by_rate[rate] = (
            V89HumanTradePlayer.forced_by_rate.get(rate, 0) + 1
        )

    def _embargo_reply(self, game, playable_actions):
        """During trade resolution, reject/cancel if partner is embargoed."""
        types = {a.action_type for a in playable_actions}
        if ActionType.REJECT_TRADE in types and ActionType.ACCEPT_TRADE in types:
            if _is_embargoed(game.state, _offeror_color(game.state)):
                return next(a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE)
        if ActionType.CANCEL_TRADE in types and ActionType.CONFIRM_TRADE in types:
            confirms = [a for a in playable_actions if a.action_type == ActionType.CONFIRM_TRADE]
            if confirms and all(_is_embargoed(game.state, a.value[10]) for a in confirms):
                return next(a for a in playable_actions if a.action_type == ActionType.CANCEL_TRADE)
        return None

    def _embargo_filter_decision(self, game, playable_actions, action):
        if action.action_type == ActionType.ACCEPT_TRADE:
            trade = game.state.current_trade
            if _protecting_city_fuel(game.state, self.color) and _trade_raises_city_shortfall(
                game.state, self.color, trade[5:10], trade[0:5]
            ):
                V89HumanTradePlayer.city_fuel_rejects += 1
                return next(
                    a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE
                )
            if _unfair_accept(game.state, self.color, trade):
                V89HumanTradePlayer.unfair_rejects += 1
                return next(
                    a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE
                )
            if _is_embargoed(game.state, _offeror_color(game.state)):
                V89HumanTradePlayer.embargo_rejects += 1
                return next(
                    a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE
                )
        if action.action_type == ActionType.CONFIRM_TRADE:
            partner = action.value[10]
            if _is_embargoed(game.state, partner):
                V89HumanTradePlayer.embargo_rejects += 1
                cancel = next(
                    (a for a in playable_actions if a.action_type == ActionType.CANCEL_TRADE),
                    None,
                )
                if cancel is not None:
                    return cancel
        return action

    def _best_build(self, playable_actions):
        builds = [a for a in playable_actions if a.action_type in _PORT_BUILD_RANK]
        if not builds:
            return None
        return min(builds, key=lambda a: _PORT_BUILD_RANK[a.action_type])

    def _suppress_offer(self, game, playable_actions, action):
        """Skip offering when a build is ready, or this turn already hit the complete-cap."""
        if action.action_type != ActionType.OFFER_TRADE:
            return action
        # Road-building card / free-road follow-up: OFFER is illegal (often pre-roll).
        if not _offer_legal_now(game.state, playable_actions):
            V89HumanTradePlayer.suppressed_offers += 1
            road = next(
                (
                    a
                    for a in playable_actions
                    if a.action_type == ActionType.BUILD_ROAD
                ),
                None,
            )
            return road or (list(playable_actions) or [action])[0]
        build = self._best_build(playable_actions)
        if build is not None:
            V89HumanTradePlayer.suppressed_offers += 1
            return build
        if getattr(game.state, "completed_trades_turn", 0) >= _COMPLETE_CAP:
            V89HumanTradePlayer.suppressed_offers += 1
            kept = [a for a in playable_actions if a.action_type != ActionType.OFFER_TRADE]
            return (kept or list(playable_actions))[0]
        return action

    def _rewrite_bank_to_port(self, game, playable_actions, action):
        """Prefer port rates over 4:1; drop frivolous 4:1 when hand is already safe."""
        if action.action_type != ActionType.MARITIME_TRADE:
            return action
        if _maritime_rate(action) != 4:
            return action
        give, get = action.value[0], action.value[4]
        # Same give→get at 2:1/3:1.
        ports = [
            a
            for a in playable_actions
            if a.action_type == ActionType.MARITIME_TRADE
            and _maritime_rate(a) in (2, 3)
            and a.value[0] == give
            and a.value[4] == get
        ]
        if not ports:
            # Same get via any port-rate give (3:1 often unlocks different give).
            ports = [
                a
                for a in playable_actions
                if a.action_type == ActionType.MARITIME_TRADE
                and _maritime_rate(a) in (2, 3)
                and a.value[4] == get
            ]
        if ports:
            V89HumanTradePlayer.bank_to_port += 1
            return min(ports, key=_maritime_rate)

        # Any port-rate dump beats 4:1 when overweight (even if `get` differs).
        if _hand_size(game.state, self.color) > 7:
            any_port = [
                a
                for a in playable_actions
                if a.action_type == ActionType.MARITIME_TRADE and _maritime_rate(a) in (2, 3)
            ]
            if any_port and _protecting_city_fuel(game.state, self.color):
                short = _city_card_shortfall(game.state, self.color)
                safe = [
                    a
                    for a in any_port
                    if not (
                        short > 0
                        and _maritime_spends_needed_city_fuel(a, game.state, self.color)
                    )
                ]
                pool = safe or any_port

                def _dump_key(a):
                    got = _maritime_gets(a)
                    fuel_get = 0 if got in ("ORE", "WHEAT") else 1
                    junk = 0 if _maritime_gives_only_junk(a) else 1
                    return (fuel_get, junk, _maritime_rate(a))

                V89HumanTradePlayer.bank_to_port += 1
                return min(pool, key=_dump_key)
            if any_port:
                V89HumanTradePlayer.bank_to_port += 1
                return min(any_port, key=_maritime_rate)

        # No port alternative: keep 4:1 only if critical (unlocks build or hand >7).
        if self._four_is_critical(game, action):
            return action
        V89HumanTradePlayer.blocked_4to1 += 1
        build = self._best_build(playable_actions)
        if build is not None:
            return build
        end = next(
            (a for a in playable_actions if a.action_type == ActionType.END_TURN),
            None,
        )
        return end if end is not None else action

    def _four_is_critical(self, game, trade) -> bool:
        from catanatron.models.actions import generate_playable_actions

        before_builds = {
            a.action_type
            for a in generate_playable_actions(game.state)
            if a.action_type in _PORT_BUILD_RANK
        }
        before_hand = _hand_size(game.state, self.color)
        g2 = game.copy()
        try:
            g2.execute(trade)
        except Exception:
            return False
        after_acts = generate_playable_actions(g2.state)
        if any(
            t not in before_builds and any(a.action_type == t for a in after_acts)
            for t in _PORT_BUILD_TYPES
        ):
            return True
        return before_hand > 7 and _hand_size(g2.state, self.color) <= 7

    def _prefer_port_maritime(self, game, playable_actions):
        """2:1/3:1 that unlocks a build, cuts city shortfall, or dumps >7."""
        from catanatron.models.actions import generate_playable_actions

        # During city hunt / overweight protect, also consider 4:1 junk→ore/wheat
        # (and shortfall cuts) when roads are held and no 3:1 is available.
        engine = _port_city_engine(game.state, self.color)
        hunting = _hunting_first_city(game.state, self.color)
        protecting_early = _protecting_city_fuel(game.state, self.color)
        hand_n = _hand_size(game.state, self.color)
        rates_ok = (
            (2, 3, 4)
            if (engine and hunting) or (protecting_early and hand_n > 7)
            else (2, 3)
        )
        ports = [
            a
            for a in playable_actions
            if a.action_type == ActionType.MARITIME_TRADE and _maritime_rate(a) in rates_ok
        ]
        if not ports:
            return None
        protecting = _protecting_city_fuel(game.state, self.color)
        before_builds = {
            a.action_type for a in playable_actions if a.action_type in _PORT_BUILD_RANK
        }
        before_hand = _hand_size(game.state, self.color)
        # Port-city engine: force city trades from hand ≥4; otherwise ≥6.
        force_city_trade = before_hand >= (4 if engine else 6)
        before_short = _city_card_shortfall(game.state, self.color) if protecting else 0
        # kind: 0=unlock city, 1=cut city shortfall, 2=safe dump
        best = None
        for trade in ports:
            if _early_ore_buy(game.state, self.color, trade):
                continue
            g2 = game.copy()
            try:
                g2.execute(trade)
            except Exception:
                continue
            after_acts = generate_playable_actions(g2.state)
            unlocked = [
                t
                for t in _PORT_BUILD_TYPES
                if t not in before_builds and any(a.action_type == t for a in after_acts)
            ]
            rate = _maritime_rate(trade)
            spends_fuel = _maritime_spends_needed_city_fuel(trade, game.state, self.color)
            if unlocked:
                # While saving for a city, only force maritime that unlocks a city
                # (not another settlement paid with ore/wheat) — and only at hand ≥6.
                if protecting and ActionType.BUILD_CITY not in unlocked:
                    pass  # may still count as shortfall progress below
                else:
                    rank = min(_PORT_BUILD_RANK[t] for t in unlocked)
                    city_unlock = ActionType.BUILD_CITY in unlocked
                    if protecting and city_unlock and force_city_trade:
                        cand = (0, rank, rate, trade)
                        if best is None or cand < best:
                            best = cand
                        continue
                    if not protecting:
                        # A road/dev unlock must also bring our nearest build closer (no
                        # roads past an open spot, no dev paid with settlement cards).
                        if ActionType.BUILD_SETTLEMENT not in unlocked and not city_unlock:
                            hand = _hand_counts(game.state, self.color)
                            give, get = _maritime_vectors(trade)
                            after = [hand[i] - give[i] + get[i] for i in range(5)]
                            if _build_distance(game.state, self.color, after) >= _build_distance(
                                game.state, self.color, hand
                            ):
                                continue
                        cand = (0, rank, rate, trade)
                        if best is None or cand < best:
                            best = cand
                        continue
            if not protecting and not _city_plan(game.state, self.color) and rate <= 3:
                # Expand plan: port surplus into roads/settlement cards (nearest build closer,
                # without spending cards that build needs).
                give, get = _maritime_vectors(trade)
                hand = _hand_counts(game.state, self.color)
                now = _build_distance(game.state, self.color, hand)
                given_only = [hand[i] - give[i] for i in range(5)]
                after = [given_only[i] + get[i] for i in range(5)]
                then = _build_distance(game.state, self.color, after)
                if now < 99 and then < now and _build_distance(game.state, self.color, given_only) == now:
                    cand = (1, then, rate, trade)
                    if best is None or cand < best:
                        best = cand
                    continue
            if protecting and force_city_trade:
                after_short = _city_card_shortfall(g2.state, self.color)
                # During first-city hunt, any shortfall cut counts (ore-port → wheat OK
                # even if it spends ore, as long as net city distance shrinks).
                if after_short < before_short and (hunting or not spends_fuel):
                    cand = (1, after_short, rate, trade)
                    if best is None or cand < best:
                        best = cand
                    continue
            after_hand = _hand_size(g2.state, self.color)
            # Any port dump that shrinks an overweight hand (not only ≤7 in one trade).
            if before_hand > 7 and after_hand < before_hand:
                got = _maritime_gets(trade)
                # While still short a city, never dump needed ore/wheat — only
                # junk→ore/wheat or wood/brick/sheep gives. No fuel-dump fallback.
                if protecting and before_short > 0 and spends_fuel:
                    continue
                fuel_get = 0 if got in ("ORE", "WHEAT") else 1
                junk = 0 if _maritime_gives_only_junk(trade) else 1
                cand = (2, fuel_get, junk, after_hand, rate, trade)
                if best is None or cand < best:
                    best = cand
        return None if best is None else best[-1]


class V89PortBuildPlayer(V89HumanTradePlayer):
    """Orange seat: human trading + expand-first / port-city engine.

    - Expand-first until a 3rd building: only settles/roads that complete a **missing
      resource** when one is missing; hold once that tip is on the network.
    - If a city is already affordable, take it immediately (even during expand-first).
    - **Port-city engine** (all five resources + ore/wheat + 2:1 port): until 1st city
      hold roads, hunt city, force shortfall ports at hand ≥4; one-card-short chase
      wheat/ore. While saving for a city no trade may raise the effective shortfall
      (spare ore/wheat counted at our own best port rate).
    - Plan (``_city_plan``, recomputed every turn): city vs expand by expected rounds to
      the next VP from our own production, hand, trade rates and roads to a legal spot.
      Every city-only rule (hunt, ore/wheat protection, dev timing) needs the city plan.
    - City plan: no DEV before the 1st city unless a discard is likely or the dev is spare
      (no build within one card, cards not needed by it); after it, settle
      > dev > road/end (keep cards when one card from the next build).
    - City target: settlement whose pips are scarcest for the plan (`_city_node_value`).
    - Roads: steer toward stronger expand targets when not holding / hunting.

    Used for the seat being evaluated; the others use ``V89HumanTradePlayer``
    (``simulate.assign_tested_seat``).
    """

    LABEL = "v89w-port-build"
    city_overrides = 0
    city_fuel_guards = 0
    dev_holds = 0
    dev_buys = 0
    overweight_sinks = 0
    early_expand_roads = 0
    early_expand_settles = 0
    early_ore_blocks = 0
    early_dev_buys = 0
    # Back-compat aliases for older audits.
    missing_resource_roads = 0
    missing_resource_expands = 0

    def decide(self, game, playable_actions):
        rob = _rob_highest_vp_action(game.state, self.color, playable_actions)
        if rob is not None:
            V89HumanTradePlayer.robber_highest_vp += 1
            return rob

        embargo = self._embargo_reply(game, playable_actions)
        if embargo is not None:
            V89HumanTradePlayer.embargo_rejects += 1
            return embargo

        # Affordable city wins, unless we are expanding and a settlement is buildable now.
        cities = [a for a in playable_actions if a.action_type == ActionType.BUILD_CITY]
        if cities and not self._expanding_now(game, playable_actions):
            V89PortBuildPlayer.city_overrides += 1
            return _best_city_action(game.state, self.color, cities)

        # Race the first midgame expand (port / missing resource / high dots) before saving.
        if _in_expand_first(game.state, self.color):
            expand_settle = _best_expand_settle(
                game.state, self.color, playable_actions
            )
            if expand_settle is not None:
                V89PortBuildPlayer.early_expand_settles += 1
                V89PortBuildPlayer.missing_resource_expands += 1
                return expand_settle

        # Raise completed deals: accept/confirm freely unless embargoed.
        friendly = self._friendly_domestic(game, playable_actions)
        if friendly is not None:
            return friendly

        chase = self._chase_build_offer(game, playable_actions)
        if chase is not None:
            return chase

        # One wheat/ore short of a city: take bank/port junk→that card before ending.
        one_short = self._chase_city_one_short(game, playable_actions)
        if one_short is not None:
            self._count_forced(one_short)
            return one_short

        # Port/bank that unlocks a build — during expand-first this is how ore→sheep
        # lands the first settle before we sprawl another road.
        pick = self._prefer_port_maritime(game, playable_actions)
        if pick is not None:
            self._count_forced(pick)
            return pick

        if _in_expand_first(game.state, self.color):
            toward = _best_road_toward_expand(
                game.state, self.color, playable_actions
            )
            if toward is not None:
                V89PortBuildPlayer.early_expand_roads += 1
                V89PortBuildPlayer.missing_resource_roads += 1
                return toward

        # After N confirms this turn, fill spent_offers so vnet hits OFFER_CAP.
        self._stop_offers_after_completes(game)

        action = super().decide(game, playable_actions)
        if _early_ore_buy(game.state, self.color, action):
            V89PortBuildPlayer.early_ore_blocks += 1
            action = _best_road_toward_expand(game.state, self.color, playable_actions) or next(
                (a for a in playable_actions if a.action_type == ActionType.END_TURN), action
            )
        action = self._rewrite_bank_to_port(game, playable_actions, action)
        action = self._suppress_offer(game, playable_actions, action)
        action = self._guard_city_fuel(game, playable_actions, action)
        action = self._prefer_city_over_sprawl(game, playable_actions, action)
        # Still one-short after the net: don't END — chase the last city card.
        if action.action_type == ActionType.END_TURN:
            chase = self._chase_city_one_short(game, playable_actions)
            if chase is not None:
                self._count_forced(chase)
                action = chase
        # Expand-first: never take a settle that adds no missing resource while one remains.
        if (
            _in_expand_first(game.state, self.color)
            and action.action_type == ActionType.BUILD_SETTLEMENT
            and _missing_resources(game.state, self.color)
            and not (_city_first_expand(game.state, self.color)
                     and _expand_spot_allowed(game.state, self.color, int(action.value)))
            and not (
                _node_resource_names(game.state, int(action.value))
                & _missing_resources(game.state, self.color)
            )
        ):
            toward = _best_road_toward_expand(
                game.state, self.color, playable_actions
            )
            end = next(
                (a for a in playable_actions if a.action_type == ActionType.END_TURN),
                None,
            )
            action = toward or end or action
        # Hold roads: missing-resource tip, or port-city engine until first city.
        hold_roads = (
            (
                _in_expand_first(game.state, self.color)
                and bool(_pending_expand_tips(game.state, self.color))
            )
            or _engine_until_first_city(game.state, self.color)
        )
        if hold_roads and action.action_type == ActionType.BUILD_ROAD:
            # Keep the road only as a wood/brick sink when already overweight.
            if _hand_size(game.state, self.color) <= 7:
                end = next(
                    (
                        a
                        for a in playable_actions
                        if a.action_type == ActionType.END_TURN
                    ),
                    None,
                )
                if end is not None:
                    action = end
        # No expand-road steering while holding roads or hunting the first city.
        suppress_steer = hold_roads or _hunting_first_city(game.state, self.color)
        if not suppress_steer:
            steered = _prefer_road_toward_expand(
                game.state, self.color, playable_actions, action
            )
            if steered is not action and steered is not None:
                V89PortBuildPlayer.early_expand_roads += 1
                V89PortBuildPlayer.missing_resource_roads += 1
                action = steered
        action = self._dev_and_overweight_policy(game, playable_actions, action)
        action = self._embargo_filter_decision(game, playable_actions, action)
        return self._spend_down_if_risky(game, playable_actions, action)

    def _dev_and_overweight_policy(self, game, playable_actions, action):
        """Dev timing for seats that produce ore + wheat, under the city plan only.

        - Before the first city, a spare dev (``_dev_is_spare``: no build within one card)
          is bought instead of ending the turn, and is never held back by the rules below.
        - Before the first expansion, with a qualifying spot within two roads: no dev card
          unless holding is risky (the settlement needs the sheep and wheat).
        - City plan, before the first city: no dev card unless holding is risky.
        - After the first city: settlement first; under the city plan a dev beats a road
          or ending the turn, but never spends the last cards of a build one card away.
        - Expand plan (``_city_plan`` false): roads and end-turns are left to the net.
        """
        from catanatron.models.enums import CITY

        state = game.state
        if state.current_prompt != ActionPrompt.PLAY_TURN:
            return action
        has_city = bool(state.buildings_by_color[self.color][CITY])
        dev = next(
            (a for a in playable_actions if a.action_type == ActionType.BUY_DEVELOPMENT_CARD),
            None,
        )
        spare = dev is not None and _dev_is_spare(state, self.color)
        if not has_city and spare and action.action_type in (ActionType.END_TURN, ActionType.BUY_DEVELOPMENT_CARD):
            if action.action_type == ActionType.END_TURN:
                V89PortBuildPlayer.early_dev_buys += 1
            return dev
        if (
            action.action_type == ActionType.BUY_DEVELOPMENT_CARD
            and _early_expand_target_roads(state, self.color) is not None
            and not _discard_risky(state, self.color)
        ):
            V89PortBuildPlayer.dev_holds += 1
            toward = _best_road_toward_expand(state, self.color, playable_actions)
            end = next((a for a in playable_actions if a.action_type == ActionType.END_TURN), None)
            return toward or end or action
        if not _has_ore_wheat_production(state, self.color):
            return action
        city_plan = _city_plan(state, self.color)
        over = _discard_risky(state, self.color)
        settles = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
        end = next((a for a in playable_actions if a.action_type == ActionType.END_TURN), None)

        if (
            action.action_type == ActionType.BUY_DEVELOPMENT_CARD
            and not has_city
            and not over
            and city_plan
        ):
            V89PortBuildPlayer.dev_holds += 1
            return end or action

        if has_city and action.action_type in (ActionType.END_TURN, ActionType.BUILD_ROAD):
            if settles:
                return _best_expand_settle(state, self.color, playable_actions) or settles[0]
            if city_plan and dev is not None and not _dev_breaks_near_build(state, self.color):
                V89PortBuildPlayer.dev_buys += 1
                return dev
        return action

    def _expanding_now(self, game, playable_actions) -> bool:
        """Expand plan and a settlement, a road toward a legal spot, or a ready first-expansion tip."""
        if _city_plan(game.state, self.color):
            return False
        if any(a.action_type == ActionType.BUILD_SETTLEMENT for a in playable_actions):
            return True
        if _in_expand_first(game.state, self.color) and _pending_expand_tips(game.state, self.color):
            return True
        return _best_road_toward_expand(game.state, self.color, playable_actions) is not None

    def _prefer_city_over_sprawl(self, game, playable_actions, action):
        """When a city is affordable, take the best one instead of sprawl / casual trades.

        Under the expand plan a settlement or road the net chose is kept.
        """
        cities = [a for a in playable_actions if a.action_type == ActionType.BUILD_CITY]
        if not cities:
            return action
        if action.action_type != ActionType.BUILD_CITY and action.action_type not in _YIELD_TO_CITY:
            return action
        if action.action_type in (ActionType.BUILD_SETTLEMENT, ActionType.BUILD_ROAD) and not _city_plan(
            game.state, self.color
        ):
            return action
        V89PortBuildPlayer.city_overrides += 1
        return _best_city_action(game.state, self.color, cities)

    def _chase_city_one_short(self, game, playable_actions):
        """If one ore/wheat short of a city, take junk→that card (don't end turn)."""
        if game.state.current_prompt != ActionPrompt.PLAY_TURN:
            return None
        if not (
            _hunting_first_city(game.state, self.color)
            or _protecting_city_fuel(game.state, self.color)
        ):
            return None
        # Roll / robber / discard / road-building card follow-up first.
        if any(
            a.action_type
            in (
                ActionType.ROLL,
                ActionType.DISCARD_RESOURCE,
                ActionType.MOVE_ROBBER,
            )
            for a in playable_actions
        ):
            return None
        if getattr(game.state, "is_road_building", False):
            return None
        need = _city_one_card_short(game.state, self.color)
        if need is None:
            return None
        before_short = _city_card_shortfall(game.state, self.color)
        best = None
        for trade in playable_actions:
            if trade.action_type != ActionType.MARITIME_TRADE:
                continue
            if _maritime_gets(trade) != need:
                continue
            g2 = game.copy()
            try:
                g2.execute(trade)
            except Exception:
                continue
            after_short = _city_card_shortfall(g2.state, self.color)
            if after_short >= before_short:
                continue
            # Prefer junk→need, then cheaper rate (don't burn the other city fuel).
            junk = 0 if _maritime_gives_only_junk(trade) else 1
            cand = (junk, _maritime_rate(trade), trade)
            if best is None or cand < best:
                best = cand
        if best is not None:
            return best[-1]
        if not _offer_legal_now(game.state, playable_actions):
            return None
        # Prefer an offer that asks for the missing city card.
        for offer in playable_actions:
            if offer.action_type != ActionType.OFFER_TRADE:
                continue
            ask = offer.value[5:10]
            gives = offer.value[0:5]
            need_i = _RES.index(need)
            if int(ask[need_i]) <= 0:
                continue
            # Don't give away the other city fuel we still need.
            if _offer_gives_needed_city_fuel(offer, game.state, self.color):
                continue
            hand = _hand_counts(game.state, self.color)
            if any(hand[i] < int(gives[i]) for i in range(5)):
                continue
            return offer
        # Catanatron never lists OFFER_TRADE in playable_actions — invent one.
        return _synth_city_chase_offer(game.state, self.color, need)

    def _guard_city_fuel(self, game, playable_actions, action):
        """Don't dump ore/wheat while protecting (first-city hunt or close hand).

        Port-city engine until 1st city: no DEV unless already in-hand at hand ≤7;
        defer roads (unless overweight); defer settles while hunting / close.
        """
        if not _protecting_city_fuel(game.state, self.color):
            return action
        hand_over = _hand_size(game.state, self.color) > 7
        hunting = _hunting_first_city(game.state, self.color)
        close = _close_to_city_hand(game.state, self.color)
        engine = _port_city_engine(game.state, self.color)
        until_first = _engine_until_first_city(game.state, self.color)

        if action.action_type == ActionType.BUILD_SETTLEMENT:
            # First-city hunt or close hand: prefer upgrade over another settle.
            # Engine after 1st city allows opportunistic settles when not close.
            if hunting or close:
                V89PortBuildPlayer.city_fuel_guards += 1
                end = next(
                    (a for a in playable_actions if a.action_type == ActionType.END_TURN),
                    None,
                )
                if until_first:
                    return end or action
                road = next(
                    (
                        a
                        for a in playable_actions
                        if a.action_type == ActionType.BUILD_ROAD
                    ),
                    None,
                )
                return road or end or action

        if action.action_type == ActionType.BUILD_ROAD and (
            hunting or until_first
        ):
            if not hand_over:
                V89PortBuildPlayer.city_fuel_guards += 1
                end = next(
                    (
                        a
                        for a in playable_actions
                        if a.action_type == ActionType.END_TURN
                    ),
                    None,
                )
                return end if end is not None else action

        if action.action_type == ActionType.PLAY_ROAD_BUILDING and (
            hunting or until_first
        ):
            # Free roads still sprawl the engine — hold until the first city.
            if not hand_over:
                V89PortBuildPlayer.city_fuel_guards += 1
                end = next(
                    (
                        a
                        for a in playable_actions
                        if a.action_type == ActionType.END_TURN
                    ),
                    None,
                )
                return end if end is not None else action

        if action.action_type == ActionType.OFFER_TRADE and _offer_gives_needed_city_fuel(
            action, game.state, self.color
        ):
            V89PortBuildPlayer.city_fuel_guards += 1
            kept = [
                a for a in playable_actions if a.action_type != ActionType.OFFER_TRADE
            ]
            return (kept or list(playable_actions))[0]

        if action.action_type == ActionType.MARITIME_TRADE and _maritime_spends_needed_city_fuel(
            action, game.state, self.color
        ):
            # Prefer junk dumps / city-fuel gains over spending needed ore/wheat.
            alts = [
                a
                for a in playable_actions
                if a.action_type == ActionType.MARITIME_TRADE
                and not _maritime_spends_needed_city_fuel(a, game.state, self.color)
            ]
            if alts:
                V89PortBuildPlayer.city_fuel_guards += 1
                # Prefer trades that get ore/wheat, then junk-only gives, then cheaper rate.
                def _alt_key(a):
                    got = _maritime_gets(a)
                    fuel_get = 0 if got in ("ORE", "WHEAT") else 1
                    junk = 0 if _maritime_gives_only_junk(a) else 1
                    return (fuel_get, junk, _maritime_rate(a))

                return min(alts, key=_alt_key)
            if hand_over:
                # Overweight: only junk gives (or junk→ore/wheat). Never spend
                # needed ore/wheat while still short a city.
                safe = [
                    a
                    for a in playable_actions
                    if a.action_type == ActionType.MARITIME_TRADE
                    and not _maritime_spends_needed_city_fuel(a, game.state, self.color)
                ]
                if safe:
                    V89PortBuildPlayer.city_fuel_guards += 1

                    def _safe_key(a):
                        got = _maritime_gets(a)
                        fuel_get = 0 if got in ("ORE", "WHEAT") else 1
                        junk = 0 if _maritime_gives_only_junk(a) else 1
                        return (fuel_get, junk, _maritime_rate(a))

                    return min(safe, key=_safe_key)
            V89PortBuildPlayer.city_fuel_guards += 1
            end = next(
                (a for a in playable_actions if a.action_type == ActionType.END_TURN),
                None,
            )
            return end if end is not None else action

        return action


class V89TrialPlayer(V89PortBuildPlayer):
    """Shared strategy: surplus ports, useful 1:1 swaps, post-setup city/port expansion,
    and a second opening settlement scored as a pair with the first. A hex both
    settlements touch counts once, and a missing resource includes ore. When two city
    spots score close, the city goes where it piles least onto our biggest resource.

    After setup, city players score their first expansion with one combined value, and a
    surplus 2:1 port one road farther can win after paying a road cost. The first opening
    settlement and both opening roads still use the previous rules.
    """

    LABEL = "v89w-trial-city-port"
    RULES = frozenset({"city", "port"})

    def decide(self, game, playable_actions):
        token = _trial_strategy.set(True)
        expand = _expand_rules.set(frozenset() if game.state.is_initial_build_phase else self.RULES)
        try:
            if game.state.is_initial_build_phase and _num_buildings(game.state, self.color) == 1:
                settles = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
                if settles:
                    return _best_opening_second(game.state, self.color, settles)
            return super().decide(game, playable_actions)
        finally:
            _expand_rules.reset(expand)
            _trial_strategy.reset(token)


# Second opening settlement. The first settlement still uses the previous rule.
# A pair is scored by production (a shared hex once), then by whether it can build
# settlements and cities, then by a 2:1 port that matches what the pair actually
# produces. No board or node is named.
_OPEN_HOLE = 2  # pips lost for each of the five resources the pair does not produce
_OPEN_PORT = 3  # value of a 2:1 port when the pair has a real supply of that resource
_OPEN_PORT_PIPS = 5  # pair pips of the port resource before the port counts
_OPEN_PORT_SPOT = 6  # the port settlement itself must be a normal production spot
_OPEN_SETTLE_RES = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE")


def _opening_pair_pips(state, nodes) -> dict:
    """Pair production. A hex touched by two of the settlements counts once."""
    pips = {r: 0 for r in _RES}
    seen = set()
    for node in nodes:
        for t in state.board.map.adjacent_tiles.get(node, []):
            if t.resource is not None and t.number and t.id not in seen:
                seen.add(t.id)
                pips[str(t.resource)] += 6 - abs(7 - int(t.number))
    return pips


def _opening_second_key(state, color, node: int) -> tuple:
    """Rank a second opening settlement by the pair it forms with the first."""
    from catanatron.models.enums import SETTLEMENT

    owned = list(state.buildings_by_color[color][SETTLEMENT])
    pair = _opening_pair_pips(state, owned + [node])
    added = sum(_opening_pair_pips(state, [node]).values())
    score = float(sum(pair.values()))
    score -= _OPEN_HOLE * sum(pair[r] == 0 for r in _OPEN_SETTLE_RES)
    on_port, port_res = _node_port_resource(state, node)
    if (
        on_port
        and port_res
        and pair[port_res] >= _OPEN_PORT_PIPS
        and added >= _OPEN_PORT_SPOT
    ):
        score += _OPEN_PORT
    # City fuel breaks a tie only. It does not outweigh production or a missing resource.
    city = min(pair["ORE"], pair["WHEAT"])
    return (score, sum(pair.values()), city, added, -node)


def _best_opening_second(state, color, settles):
    return max(settles, key=lambda a: _opening_second_key(state, color, int(a.value)))


class V89OpeningTrialPlayer(V89TrialPlayer):
    """Local trial: second opening settlement scored as a pair with the first.

    The first settlement and both opening roads still use the previous rules.
    """

    LABEL = "v89w-trial-opening"

    def decide(self, game, playable_actions):
        if game.state.is_initial_build_phase and _num_buildings(game.state, self.color) == 1:
            settles = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
            if settles:
                token = _trial_strategy.set(True)
                expand = _expand_rules.set(frozenset())
                try:
                    return _best_opening_second(game.state, self.color, settles)
                finally:
                    _expand_rules.reset(expand)
                    _trial_strategy.reset(token)
        return super().decide(game, playable_actions)


class V89ExpandTrialPlayer(V89TrialPlayer):
    """Local trial: city + port expansion, plus the chain tie-break."""

    LABEL = "v89w-trial-expand-all"
    RULES = frozenset({"city", "port", "chain"})

    def decide(self, game, playable_actions):
        token = _expand_rules.set(frozenset() if game.state.is_initial_build_phase else self.RULES)
        try:
            return super().decide(game, playable_actions)
        finally:
            _expand_rules.reset(token)


class V89CityExpandTrialPlayer(V89ExpandTrialPlayer):
    LABEL = "v89w-trial-expand-city"
    RULES = frozenset({"city"})


class V89PortExpandTrialPlayer(V89ExpandTrialPlayer):
    LABEL = "v89w-trial-expand-port"
    RULES = frozenset({"port"})


class V89ChainExpandTrialPlayer(V89ExpandTrialPlayer):
    LABEL = "v89w-trial-expand-chain"
    RULES = frozenset({"chain"})
