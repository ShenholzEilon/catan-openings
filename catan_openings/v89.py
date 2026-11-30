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
from pathlib import Path

from catanatron.models.enums import ActionType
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


def _expand_node_score(state, color, node: int) -> tuple[int, int, int]:
    """Rank an expansion vertex: missing resource, then port, then dots.

    Generic early-race priority — not board-specific. If nothing is missing, ports
    and high-dot nodes lead instead.
    """
    missing = _missing_resources(state, color)
    return (
        len(_node_resource_names(state, node) & missing),
        1 if _node_has_port(state, node) else 0,
        _node_dots_quick(state, node),
    )


def _expand_node_scalar(state, color, node: int) -> int:
    miss, port, dots = _expand_node_score(state, color, node)
    return miss * 100 + port * 20 + dots


def _num_buildings(state, color) -> int:
    from catanatron.models.enums import CITY, SETTLEMENT

    return len(state.buildings_by_color[color][SETTLEMENT]) + len(
        state.buildings_by_color[color][CITY]
    )


def _in_expand_first(state, color) -> bool:
    """True until the seat has placed its first midgame expansion settle."""
    return _num_buildings(state, color) <= 2


def _best_expand_settle(state, color, playable_actions):
    """Best legal settlement for early expand (missing > port > dots)."""
    scored = []
    for a in playable_actions:
        if a.action_type != ActionType.BUILD_SETTLEMENT:
            continue
        node = int(a.value)
        miss, port, dots = _expand_node_score(state, color, node)
        scored.append((miss, port, dots, node, a))
    if not scored:
        return None
    scored.sort(key=lambda t: (-t[0], -t[1], -t[2], t[3]))
    return scored[0][4]


def _road_expand_score(state, color, edge) -> int:
    """How well a road steps onto a strong *nearby* expand vertex.

    Only the far endpoint counts (no multi-hop port magnet) — early race is local.
    """
    from catanatron.models.enums import CITY, SETTLEMENT

    owned = set(state.buildings_by_color[color][SETTLEMENT]) | set(
        state.buildings_by_color[color][CITY]
    )
    a, b = int(edge[0]), int(edge[1])
    if a in owned and b not in owned:
        far = b
    elif b in owned and a not in owned:
        far = a
    else:
        return max(_expand_node_scalar(state, color, n) for n in (a, b))
    return _expand_node_scalar(state, color, far)


def _best_road_toward_expand(state, color, playable_actions):
    """Best legal road that advances toward a strong expand node (score > 0)."""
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
    return scored[0][2]


def _prefer_road_toward_expand(state, color, playable_actions, action):
    """Steer a BUILD_ROAD choice toward a stronger expand target when one exists.

    Setup fans and early expand roads both qualify (port / missing resource / dots).
    """
    if action is None or action.action_type != ActionType.BUILD_ROAD:
        return action
    best = _best_road_toward_expand(state, color, playable_actions)
    if best is None:
        return action
    chosen = _road_expand_score(state, color, action.value)
    best_score = _road_expand_score(state, color, best.value)
    if chosen >= best_score:
        return action
    return best


def _city_card_shortfall(state, color) -> int:
    """How many ore/wheat cards still needed for one city (3 ore + 2 wheat)."""
    hand = _hand_counts(state, color)
    return max(0, 3 - hand[_ORE_I]) + max(0, 2 - hand[_WHEAT_I])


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


def _hunting_first_city(state, color) -> bool:
    """After the first expand, push hard for the first city (master-like pace).

    Requires ore+wheat *in hand* (not tile feedstock) and an upgradable settlement.
    Lifts once any city exists — later cities use close-hand saving only.
    """
    from catanatron.models.enums import CITY, SETTLEMENT

    if _in_expand_first(state, color):
        return False
    if state.buildings_by_color[color][CITY]:
        return False
    if not state.buildings_by_color[color][SETTLEMENT]:
        return False
    return _hand_has_ore_and_wheat(state, color)


def _protecting_city_fuel(state, color) -> bool:
    """Save ore/wheat for cities after expand-first ends.

    - Expand-first (≤2 buildings): off (race the board).
    - Until the first city, if ore+wheat are in hand: on (first-city hunt).
    - After that: only when the hand is already close (2W+1O or 2O+1W).
    """
    from catanatron.models.enums import SETTLEMENT

    if _in_expand_first(state, color):
        return False
    if not state.buildings_by_color[color][SETTLEMENT]:
        return False
    if _hunting_first_city(state, color):
        return True
    return _close_to_city_hand(state, color)


def _maritime_spends_needed_city_fuel(action, state, color) -> bool:
    """True if this maritime spends ore/wheat still required for a city."""
    hand = _hand_counts(state, color)
    gives = _maritime_give_names(action)
    if hand[_ORE_I] < 3 and "ORE" in gives:
        return True
    if hand[_WHEAT_I] < 2 and "WHEAT" in gives:
        return True
    return False


def _offer_gives_needed_city_fuel(action, state, color) -> bool:
    """True if our OFFER_TRADE gives away ore/wheat still needed for a city."""
    hand = _hand_counts(state, color)
    gives = action.value[0:5]
    return (hand[_ORE_I] < 3 and int(gives[_ORE_I]) > 0) or (
        hand[_WHEAT_I] < 2 and int(gives[_WHEAT_I]) > 0
    )


def _offer_asks_city_fuel(action, state, color) -> bool:
    """True if the offer asks for ore/wheat we still need for a city."""
    hand = _hand_counts(state, color)
    ask = action.value[5:10]
    return (hand[_ORE_I] < 3 and int(ask[_ORE_I]) > 0) or (
        hand[_WHEAT_I] < 2 and int(ask[_WHEAT_I]) > 0
    )


def _public_vp(state, color) -> int:
    from catanatron.state_functions import player_key

    return int(state.player_state[f"{player_key(state, color)}_VICTORY_POINTS"])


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


class V89PortBuildPlayer(V89Player):
    """Opt-in human-ish port + domestic wrapper on top of v89w.

    - Force 2:1/3:1 if it newly unlocks a build, or shrinks an overweight hand.
    - Prefer port-rate maritime over 4:1; keep 4:1 only if critical.
    - Suppress OFFER_TRADE when a build is ready or this turn already completed a deal.
    - Accept domestic trades that dump surplus for a shortage (unless partner is 7+ VP).
      Confirm stays with the value net.
    - Cap completed deals per turn (`_COMPLETE_CAP`) so friendly accept cannot loop forever.
    - Embargo accept/confirm with anyone at 7+ public VP.
    - Expand-first until a 3rd building: prefer settle/road toward port, missing resource,
      or high-dot nodes; port trades that unlock that expand are allowed (no city-save yet).
    - If a city is already affordable, take it immediately (even during expand-first).
    - After the first expand, **hunt the first city** while ore+wheat are in hand
      (protect fuel; force city-unlock / shortfall maritime only at hand size ≥6).
      Later cities: save only when the hand is close (2W+1O or 2O+1W); devs fine then.
    - Roads: steer toward stronger expand targets when better than the net's pick.

    Trainer / simulate default (`simulate.PLAYER_CLS`). Plain `V89Player` kept for A/B.
    """

    LABEL = "v89w-port-build"
    forced_trades = 0
    forced_by_rate = {2: 0, 3: 0}
    embargo_rejects = 0
    bank_to_port = 0
    blocked_4to1 = 0
    suppressed_offers = 0
    friendly_accepts = 0
    friendly_confirms = 0
    city_overrides = 0
    city_fuel_guards = 0
    early_expand_roads = 0
    early_expand_settles = 0
    # Back-compat aliases for older audits.
    missing_resource_roads = 0
    missing_resource_expands = 0

    def decide(self, game, playable_actions):
        embargo = self._embargo_reply(game, playable_actions)
        if embargo is not None:
            V89PortBuildPlayer.embargo_rejects += 1
            return embargo

        # Affordable city always wins — even in expand-first.
        cities = [a for a in playable_actions if a.action_type == ActionType.BUILD_CITY]
        if cities:
            V89PortBuildPlayer.city_overrides += 1
            return cities[0]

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
        action = self._rewrite_bank_to_port(game, playable_actions, action)
        action = self._suppress_offer(game, playable_actions, action)
        action = self._guard_city_fuel(game, playable_actions, action)
        action = self._prefer_city_over_sprawl(playable_actions, action)
        # Don't pull roads toward more expands while hunting the first city.
        if not _hunting_first_city(game.state, self.color):
            steered = _prefer_road_toward_expand(
                game.state, self.color, playable_actions, action
            )
            if steered is not action and steered is not None:
                V89PortBuildPlayer.early_expand_roads += 1
                V89PortBuildPlayer.missing_resource_roads += 1
                action = steered
        action = self._embargo_filter_decision(game, playable_actions, action)
        return action

    def _prefer_city_over_sprawl(self, playable_actions, action):
        """When a city is affordable, take it instead of sprawl / casual trades."""
        if action.action_type == ActionType.BUILD_CITY:
            return action
        if action.action_type not in _YIELD_TO_CITY:
            return action
        cities = [a for a in playable_actions if a.action_type == ActionType.BUILD_CITY]
        if not cities:
            return action
        V89PortBuildPlayer.city_overrides += 1
        return cities[0]

    def _guard_city_fuel(self, game, playable_actions, action):
        """Don't dump ore/wheat while protecting (first-city hunt or close hand).

        During first-city hunt, also defer devs (they spend the same fuel). After the
        first city, close-hand protect leaves devs alone.
        """
        if not _protecting_city_fuel(game.state, self.color):
            return action
        hand_over = _hand_size(game.state, self.color) > 7
        hunting = _hunting_first_city(game.state, self.color)

        if action.action_type == ActionType.BUILD_SETTLEMENT:
            # Prefer finishing the upgrade over sprawling another settle.
            V89PortBuildPlayer.city_fuel_guards += 1
            road = next(
                (a for a in playable_actions if a.action_type == ActionType.BUILD_ROAD),
                None,
            )
            end = next(
                (a for a in playable_actions if a.action_type == ActionType.END_TURN),
                None,
            )
            return road or end or action

        if hunting and action.action_type == ActionType.BUY_DEVELOPMENT_CARD:
            V89PortBuildPlayer.city_fuel_guards += 1
            end = next(
                (a for a in playable_actions if a.action_type == ActionType.END_TURN),
                None,
            )
            return end if end is not None else action

        if action.action_type == ActionType.OFFER_TRADE and _offer_gives_needed_city_fuel(
            action, game.state, self.color
        ):
            # Allow offers that ask for the missing city fuel; block fuel giveaways.
            if not _offer_asks_city_fuel(action, game.state, self.color):
                V89PortBuildPlayer.city_fuel_guards += 1
                kept = [
                    a for a in playable_actions if a.action_type != ActionType.OFFER_TRADE
                ]
                return (kept or list(playable_actions))[0]

        if action.action_type == ActionType.MARITIME_TRADE and _maritime_spends_needed_city_fuel(
            action, game.state, self.color
        ):
            alts = [
                a
                for a in playable_actions
                if a.action_type == ActionType.MARITIME_TRADE
                and not _maritime_spends_needed_city_fuel(a, game.state, self.color)
            ]
            if alts:
                V89PortBuildPlayer.city_fuel_guards += 1
                return min(alts, key=_maritime_rate)
            if hand_over:
                return action  # must dump something
            V89PortBuildPlayer.city_fuel_guards += 1
            end = next(
                (a for a in playable_actions if a.action_type == ActionType.END_TURN),
                None,
            )
            return end if end is not None else action

        return action

    def _stop_offers_after_completes(self, game) -> None:
        """Pad spent_offers once the complete-cap is hit so search hits offer_cap."""
        if getattr(game.state, "completed_trades_turn", 0) < _COMPLETE_CAP:
            return
        spent = getattr(game.state, "spent_offers", ())
        if len(spent) >= OFFER_CAP:
            return
        pad = OFFER_CAP - len(spent)
        # Dummy keys — only the length matters for offer_cap.
        game.state.spent_offers = (*spent, *((0,) * 10 for _ in range(pad)))

    def _friendly_domestic(self, game, playable_actions):
        """Accept helpful non-embargoed offers; leave the rest (and confirm) to the net."""
        types = {a.action_type for a in playable_actions}
        if ActionType.ACCEPT_TRADE in types and ActionType.REJECT_TRADE in types:
            offeror = _offeror_color(game.state)
            if _is_embargoed(game.state, offeror) or not _helpful_accept(
                game.state, self.color
            ):
                return None
            # While saving for a city upgrade, don't accept deals that take our ore/wheat
            # unless they also give city fuel we still need.
            if _protecting_city_fuel(game.state, self.color):
                trade = game.state.current_trade
                # We give trade[5:10], we get trade[0:5].
                hand = _hand_counts(game.state, self.color)
                we_give = trade[5:10]
                we_get = trade[0:5]
                loses_fuel = (hand[_ORE_I] < 3 and int(we_give[_ORE_I]) > 0) or (
                    hand[_WHEAT_I] < 2 and int(we_give[_WHEAT_I]) > 0
                )
                gains_fuel = (hand[_ORE_I] < 3 and int(we_get[_ORE_I]) > 0) or (
                    hand[_WHEAT_I] < 2 and int(we_get[_WHEAT_I]) > 0
                )
                if loses_fuel and not gains_fuel:
                    return None
            V89PortBuildPlayer.friendly_accepts += 1
            return next(
                a for a in playable_actions if a.action_type == ActionType.ACCEPT_TRADE
            )
        return None

    def _count_forced(self, pick) -> None:
        V89PortBuildPlayer.forced_trades += 1
        rate = _maritime_rate(pick)
        V89PortBuildPlayer.forced_by_rate[rate] = (
            V89PortBuildPlayer.forced_by_rate.get(rate, 0) + 1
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
            if _is_embargoed(game.state, _offeror_color(game.state)):
                V89PortBuildPlayer.embargo_rejects += 1
                return next(
                    a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE
                )
        if action.action_type == ActionType.CONFIRM_TRADE:
            partner = action.value[10]
            if _is_embargoed(game.state, partner):
                V89PortBuildPlayer.embargo_rejects += 1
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
        build = self._best_build(playable_actions)
        if build is not None:
            V89PortBuildPlayer.suppressed_offers += 1
            return build
        if getattr(game.state, "completed_trades_turn", 0) >= _COMPLETE_CAP:
            V89PortBuildPlayer.suppressed_offers += 1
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
            V89PortBuildPlayer.bank_to_port += 1
            return min(ports, key=_maritime_rate)

        # Any port-rate dump beats 4:1 when overweight (even if `get` differs).
        if _hand_size(game.state, self.color) > 7:
            any_port = [
                a
                for a in playable_actions
                if a.action_type == ActionType.MARITIME_TRADE and _maritime_rate(a) in (2, 3)
            ]
            if any_port:
                V89PortBuildPlayer.bank_to_port += 1
                return min(any_port, key=_maritime_rate)

        # No port alternative: keep 4:1 only if critical (unlocks build or hand >7).
        if self._four_is_critical(game, action):
            return action
        V89PortBuildPlayer.blocked_4to1 += 1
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
        """2:1/3:1 that unlocks a build, cuts city shortfall (hand≥6), or dumps >7."""
        from catanatron.models.actions import generate_playable_actions

        ports = [
            a
            for a in playable_actions
            if a.action_type == ActionType.MARITIME_TRADE and _maritime_rate(a) in (2, 3)
        ]
        if not ports:
            return None
        protecting = _protecting_city_fuel(game.state, self.color)
        hunting = _hunting_first_city(game.state, self.color)
        before_builds = {
            a.action_type for a in playable_actions if a.action_type in _PORT_BUILD_RANK
        }
        before_hand = _hand_size(game.state, self.color)
        # City-hunt / close-hand forced trades: only at 6–7+ cards (not 4–5).
        force_city_trade = before_hand >= 6
        before_short = _city_card_shortfall(game.state, self.color) if protecting else 0
        # kind: 0=unlock city, 1=cut city shortfall, 2=safe dump, 3=fuel dump last resort
        best = None
        fuel_dump_fallback = None
        for trade in ports:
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
                        # Expand-first etc.: unlocking settle/road/dev is fine at any hand.
                        cand = (0, rank, rate, trade)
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
                if protecting and spends_fuel:
                    cand = (3, after_hand, rate, trade)
                    if fuel_dump_fallback is None or cand < fuel_dump_fallback:
                        fuel_dump_fallback = cand
                    continue
                cand = (2, after_hand, rate, trade)
                if best is None or cand < best:
                    best = cand
        if best is None and fuel_dump_fallback is not None:
            best = fuel_dump_fallback
        return None if best is None else best[3]
