"""ValueFunction bots that trade with each other and dump cards before a seven.

Catanatron's built-in players never invent OFFER_TRADE (player-to-player). That
breaks scarce-resource research: a monopoly only matters if others must trade
with you. This wrapper keeps ValueFunctionPlayer for build/road/dev decisions,
and adds:

- 1-for-1 offers when we have a surplus and need a resource for a settlement or city
- accept/reject on incoming offers by the same value function
- prefer maritime dump / spend when the hand is over 7 (avoid the discard tax)

Not a full human. It is the smallest change that makes scarce and port plans
testable inside Catanatron until we migrate to an engine with stronger bots.
"""

from __future__ import annotations

from catanatron.models.enums import RESOURCES, Action, ActionPrompt, ActionType, CITY, SETTLEMENT
from catanatron.players.value import ValueFunctionPlayer, get_value_fn
from catanatron.state_functions import (
    get_player_freqdeck,
    player_freqdeck_add,
    player_freqdeck_subtract,
    player_num_resource_cards,
)


def _hand(state, color) -> list[int]:
    return list(get_player_freqdeck(state, color))


def _need_for_builds(state, color) -> list[int]:
    """How many of each resource we still want for the cheapest next settlement or city."""
    key = {r: i for i, r in enumerate(RESOURCES)}
    hand = _hand(state, color)
    want = [0] * 5
    # Settlement: W O B S (wood brick sheep wheat)
    if state.buildings_by_color[color][SETTLEMENT] or True:
        for r, n in (("WOOD", 1), ("BRICK", 1), ("SHEEP", 1), ("WHEAT", 1)):
            want[key[r]] = max(want[key[r]], max(0, n - hand[key[r]]))
    # City: 3 ore 2 wheat
    if state.buildings_by_color[color][SETTLEMENT]:
        for r, n in (("ORE", 3), ("WHEAT", 2)):
            want[key[r]] = max(want[key[r]], max(0, n - hand[key[r]]))
    return want


def _surplus(hand: list[int], want: list[int]) -> list[int]:
    """Cards we can offer without hurting the build we are aiming at."""
    out = []
    for i, h in enumerate(hand):
        keep = want[i]  # still needed
        # Keep one of a resource we produce a lot of? Prefer offering extras above 2 + need.
        spare = h - max(keep, 1)
        out.append(max(0, spare))
    return out


def _offer_actions(state, color) -> list[Action]:
    hand = _hand(state, color)
    want = _need_for_builds(state, color)
    spare = _surplus(hand, want)
    offers = []
    for give_i, give_n in enumerate(spare):
        if give_n <= 0:
            continue
        for ask_i, ask_n in enumerate(want):
            if ask_n <= 0 or ask_i == give_i:
                continue
            offering = [0] * 5
            asking = [0] * 5
            offering[give_i] = 1
            asking[ask_i] = 1
            offers.append(Action(color, ActionType.OFFER_TRADE, tuple(offering + asking)))
    return offers


class HumanishPlayer(ValueFunctionPlayer):
    """ValueFunctionPlayer + player trades + less card hoarding."""

    LABEL = "Humanish VF"

    def __init__(self, color, *args, **kwargs):
        super().__init__(color, *args, **kwargs)
        self._offers_this_turn = 0

    def decide(self, game, playable_actions):
        state = game.state
        prompt = state.current_prompt
        color = self.color

        if prompt == ActionPrompt.DECIDE_TRADE:
            return self._decide_incoming_trade(game, playable_actions)
        if prompt == ActionPrompt.DECIDE_ACCEPTEES:
            return self._best_by_value(game, playable_actions)

        if prompt == ActionPrompt.PLAY_TURN:
            # New turn after rolling resets the offer budget.
            if any(a.action_type == ActionType.ROLL for a in playable_actions):
                self._offers_this_turn = 0
            if any(a.action_type == ActionType.END_TURN for a in playable_actions):
                hand_n = player_num_resource_cards(state, color)
                if hand_n > 7:
                    dumps = [
                        a for a in playable_actions
                        if a.action_type in (
                            ActionType.MARITIME_TRADE,
                            ActionType.BUILD_ROAD,
                            ActionType.BUILD_SETTLEMENT,
                            ActionType.BUILD_CITY,
                            ActionType.BUY_DEVELOPMENT_CARD,
                        )
                    ]
                    if dumps:
                        playable_actions = dumps
                if self._offers_this_turn < 1 and hand_n >= 2:
                    offers = _offer_actions(state, color)
                    if offers and state.random.random() < 0.5:
                        self._offers_this_turn += 1
                        return state.random.choice(offers[:6])

        return super().decide(game, playable_actions)

    def _decide_incoming_trade(self, game, playable_actions):
        """ACCEPT only if the finished swap helps us. ACCEPT alone does not move cards."""
        accepts = [a for a in playable_actions if a.action_type == ActionType.ACCEPT_TRADE]
        reject = next(a for a in playable_actions if a.action_type == ActionType.REJECT_TRADE)
        if not accepts:
            return reject
        value_fn = get_value_fn(self.value_fn_builder_name, self.params.weights)
        trade = game.state.current_trade
        offering = list(trade[:5])  # giver (offeror's) cards
        asking = list(trade[5:10])  # what offeror wants from us
        # After the swap we gain `offering` and lose `asking`.
        g = game.copy()
        player_freqdeck_add(g.state, self.color, offering)
        player_freqdeck_subtract(g.state, self.color, asking)
        accept_v = value_fn(g, self.color)
        reject_v = value_fn(game, self.color)
        return accepts[0] if accept_v > reject_v else reject

    def _best_by_value(self, game, playable_actions):
        if len(playable_actions) == 1:
            return playable_actions[0]
        value_fn = get_value_fn(self.value_fn_builder_name, self.params.weights)
        best = playable_actions[0]
        best_v = float("-inf")
        for action in playable_actions:
            g = game.copy()
            g.execute(action)
            v = value_fn(g, self.color)
            if v > best_v:
                best_v = v
                best = action
        return best
