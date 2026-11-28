"""Sample finished games where the master (picking seat) won — for trainer UI."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from catanatron.game import TURNS_LIMIT, Game
from catanatron.models.enums import CITY, SETTLEMENT, ActionType
from catanatron.models.player import Color
from catanatron.state_functions import player_key

from .html_board import PLAYER_COLORS, BoardOverlay, render_html
from .master import apply_pick
from .simulate import SETUP_EPSILON, noisy_setup_choice

DEFAULT_WINS = 5
DEFAULT_MAX_SEEDS = 80
# One worker keeps the trainer HTTP thread responsive (GIL freed while child plays).
_REPLAY_WORKERS = 1


def master_vp_line(g: Game, color: Color) -> str:
    """e.g. RED: C3 S1 =7 +VPc3 -> 10 VP [3VP-card]"""
    k = player_key(g.state, color)
    ps = g.state.player_state
    cities = len(g.state.buildings_by_color[color][CITY])
    settles = len(g.state.buildings_by_color[color][SETTLEMENT])
    from_buildings = 2 * cities + settles
    has_lr = bool(ps[f"{k}_HAS_ROAD"])
    has_la = bool(ps[f"{k}_HAS_ARMY"])
    vp_cards = int(ps[f"{k}_VICTORY_POINT_IN_HAND"])
    actual = int(ps[f"{k}_ACTUAL_VICTORY_POINTS"])
    bits = [f"{color.value}:", f"C{cities}", f"S{settles}", f"={from_buildings}"]
    if has_lr:
        bits.append("+LR2")
    if has_la:
        bits.append("+LA2")
    if vp_cards:
        bits.append(f"+VPc{vp_cards}")
    bits.append(f"-> {actual} VP")
    extras = []
    if has_lr:
        extras.append("LR")
    if has_la:
        extras.append("LA")
    if vp_cards:
        extras.append(f"{vp_cards}VP-card")
    if extras:
        bits.append(f"[{' '.join(extras)}]")
    return " ".join(bits)


def _replay(base: Game, me: Color, seed: int) -> tuple[Game, dict[int, int]]:
    """Play one game; return (game, node -> per-player settle index)."""
    g = base.copy()
    rng = random.Random(seed)
    g.random = rng
    g.state.random = rng
    g.state.development_listdeck = rng.sample(
        list(base.state.development_listdeck), len(base.state.development_listdeck)
    )

    build_order: dict[int, int] = {}
    per_player: dict[str, int] = defaultdict(int)

    def note(color: Color, node: int) -> None:
        if node in build_order:
            return
        per_player[color.value] += 1
        build_order[node] = per_player[color.value]

    for c in g.state.colors:
        for n in g.state.buildings_by_color[c][SETTLEMENT]:
            note(c, n)

    setup_rng = random.Random(seed ^ 0x5E7)
    while g.state.is_initial_build_phase and g.winning_color() is None:
        if g.state.current_color() == me:
            action = g.state.current_player().decide(g, g.playable_actions)
        else:
            action = noisy_setup_choice(g, setup_rng, SETUP_EPSILON)
        g.execute(action)
        if action.action_type == ActionType.BUILD_SETTLEMENT:
            note(action.color, action.value)

    while g.winning_color() is None and g.state.num_turns < TURNS_LIMIT:
        rec = g.play_tick()
        if rec.action.action_type == ActionType.BUILD_SETTLEMENT:
            note(rec.action.color, rec.action.value)

    return g, build_order


def _overlay_master_only(
    g: Game,
    me: Color,
    seed: int,
    build_order: dict[int, int],
    master_node: int,
) -> BoardOverlay:
    city_nodes = {n for c in g.state.colors for n in g.state.buildings_by_color[c][CITY]}
    buildings: dict[int, str] = {}
    labels: dict[int, str] = {}
    for color in g.state.colors:
        hex_color = PLAYER_COLORS[color.value]
        for n in g.state.buildings_by_color[color][SETTLEMENT]:
            buildings[n] = hex_color
        for n in g.state.buildings_by_color[color][CITY]:
            buildings[n] = hex_color
    # Per-player numbers on every color's settles (helps read the board); sidebar is master-only.
    for node, seq in build_order.items():
        if node in buildings:
            labels[node] = f"{seq}{'C' if node in city_nodes else ''}"

    roads = [
        (tuple(sorted(edge)), PLAYER_COLORS[color.value])
        for edge, color in g.state.board.roads.items()
    ]
    return BoardOverlay(
        buildings=buildings,
        roads=roads,
        recommended_node=master_node,
        candidate_labels=labels,
        heading=f"Master win · seed {seed} · {g.state.num_turns} turns",
        info_lines=[master_vp_line(g, me)],
    )


def _panel_for_win(
    g: Game,
    me: Color,
    seed: int,
    build_order: dict[int, int],
    settlement: int,
) -> str:
    map_ = g.state.board.map
    ov = _overlay_master_only(g, me, seed, build_order, settlement)
    page = render_html(map_, title=f"seed {seed}", overlay=ov)
    svg = re.search(r"<svg[\s\S]*?</svg>", page).group(0)
    svg = svg.replace('width="740" height="680"', 'width="520" height="480"', 1)
    info = "".join(f"<li>{line}</li>" for line in ov.info_lines)
    return f'<section class="panel"><h3>{ov.heading}</h3>{svg}<ul>{info}</ul></section>'


def _replay_seed_job(
    base: Game, me: Color, settlement: int, seed: int
) -> tuple[int, str | None]:
    """Child-process entry: play one seed. Returns (seed, panel_html|None)."""
    from .v89 import _install

    _install()
    g, build_order = _replay(base, me, seed)
    if g.winning_color() != me:
        return seed, None
    return seed, _panel_for_win(g, me, seed, build_order, settlement)


def sample_master_wins(
    before: Game,
    color: Color,
    settlement: int,
    road: tuple[int, int],
    *,
    n_wins: int = DEFAULT_WINS,
    max_seeds: int = DEFAULT_MAX_SEEDS,
    progress=None,
) -> dict:
    """Replay until `n_wins` picking-seat wins. Same bots/setup noise as the trainer sim.

    Each seed runs in a child process so the trainer HTTP server can keep serving progress
    polls (in-thread V89 play_tick holds the GIL and made the UI look hung).
    """
    base = before.copy()
    apply_pick(base, settlement, tuple(sorted(road)))

    panels: list[str] = []
    wins = 0
    tried = 0
    # Warm the payload once in the parent; workers receive a pickled copy per seed.
    with ProcessPoolExecutor(max_workers=_REPLAY_WORKERS) as pool:
        for seed in range(max_seeds):
            tried += 1
            if progress:
                progress(wins, tried, n_wins)
            _seed, panel = pool.submit(
                _replay_seed_job, base, color, settlement, seed
            ).result()
            if panel is None:
                continue
            wins += 1
            panels.append(panel)
            if progress:
                progress(wins, tried, n_wins)
            if wins >= n_wins:
                break

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>Master wins — node {settlement}</title>
<style>
body {{ margin:0; background:#123; color:#eee; font-family:Segoe UI,Arial,sans-serif; padding:20px; }}
h1 {{ font-size:20px; margin:0 0 8px; }}
.sub {{ color:#9ab; margin-bottom:18px; font-size:13px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(520px,1fr)); gap:18px; }}
.panel {{ background:#1a3a52; border-radius:16px; padding:12px 12px 8px; border:2px solid #2a5570; }}
.panel h3 {{ margin:0 0 8px; font-size:14px; color:#f1c40f; }}
.panel ul {{ font-size:13px; line-height:1.45; padding-left:18px; margin:8px 0 4px; list-style:none; }}
.panel svg {{ display:block; margin:0 auto; background:#24658c; border-radius:12px; }}
</style></head><body>
<h1>{wins} master wins · node {settlement} road {list(road)}</h1>
<p class="sub">Picking seat only in the stats · board labels = each color's own settle order
(1,2,3…) · C = city · gold pulse = master's first settle · tried {tried} games</p>
<div class="grid">{"".join(panels) if panels else "<p>No master wins in seed range.</p>"}</div>
</body></html>"""
    return {
        "wins": wins,
        "tried": tried,
        "html": html,
        "settlement": settlement,
        "road": list(road),
    }


def write_end_boards_html(payload: dict, path: Path) -> Path:
    path = path.resolve()
    path.write_text(payload["html"], encoding="utf-8")
    return path
