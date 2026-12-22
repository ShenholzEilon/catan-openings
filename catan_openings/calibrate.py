"""Human-line calibration: compare World Cup settlements to our opening sims."""

from __future__ import annotations

import json
import random
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable

from .explain import seat_label
from .html_board import PLAYER_COLORS, board_geometry
from .human_board import (
    N_PORTS,
    apply_human_settlement,
    game_with_seat_order,
    node_info_for_map,
    parse_port_placements,
    parse_seats,
    ports_payload_from_map,
    rebuild_map,
)
from .master import legal_settlements, recommend_pick
from .planner import PICKS_PER_BOARD, seat_color
from .simulate import Simulator

ROOT = Path(__file__).resolve().parents[1]
# Dedicated archive for human master boards (reloadable). Sim runs append here too.
HISTORY_PATH = ROOT / "master_boards.jsonl"
LEGACY_HISTORY_PATH = ROOT / "calibration_history.jsonl"
DEFAULT_GAMES = 60
DEFAULT_ROUND1_GAMES = 100
DEFAULT_ROUND2_GAMES = 400
DEFAULT_ROUND2_TOP = 4
DEFAULT_CHECKPOINT_EVERY = 500


def normalize_sim_picks(raw) -> list[int]:
    """Which of the 8 snake picks to simulate (others still place the human line)."""
    if raw is None:
        return list(range(1, PICKS_PER_BOARD + 1))
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("sim_picks must be a non-empty list of pick numbers 1–8")
    out = sorted({int(x) for x in raw})
    for p in out:
        if p < 1 or p > PICKS_PER_BOARD:
            raise ValueError(f"sim_picks values must be 1–{PICKS_PER_BOARD}, got {p}")
    return out


def count_resume_playouts(snap: dict | None) -> int:
    """How many playouts are already stored in a mid-pick resume snapshot."""
    if not snap:
        return 0
    seeds = [int(s) for s in snap.get("seeds") or []]
    seed_set = set(seeds)
    n = 0
    for raw in (snap.get("stats") or {}).values():
        per = (raw or {}).get("per_seed") or {}
        for s in per:
            if int(s) in seed_set:
                n += 1
    return n


def iter_history_entries(history_path: Path | None = None):
    """Yield jsonl entries from the master-board archive (and legacy file)."""
    paths = []
    if history_path is not None:
        paths.append(Path(history_path))
    else:
        paths.extend((HISTORY_PATH, LEGACY_HISTORY_PATH))
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_latest_case(
    case_id: str,
    *,
    history_path: Path | None = None,
    prefer_resume: bool = False,
) -> dict | None:
    """Latest entry for ``case_id``.

    If ``prefer_resume``, prefer the latest row that has ``resume_state`` or finished
    ``picks`` (checkpoint / partial). Otherwise prefer a non-partial board row.
    """
    matches = [e for e in iter_history_entries(history_path) if e.get("id") == case_id]
    if not matches:
        return None
    if prefer_resume:
        for e in reversed(matches):
            if e.get("resume_state") or e.get("partial") or e.get("picks"):
                return e
        return matches[-1]
    for e in reversed(matches):
        if not e.get("partial"):
            return e
    return matches[-1]
StatusFn = Callable[[str], None]
BUILDING_KINDS = ("settlement", "city")


def normalize_opening(opening, settlements: list[int] | None = None) -> list[dict]:
    """Snake opens 1–8: each has settlement node + road edge [a,b]."""
    if opening is None:
        if settlements is not None and len(settlements) == PICKS_PER_BOARD:
            # Legacy: settlements only — roads unknown (filled later by bot for sims).
            return [
                {"pick": i + 1, "settlement": int(n), "road": None}
                for i, n in enumerate(settlements)
            ]
        raise ValueError("opening is required")
    if not isinstance(opening, list) or len(opening) != PICKS_PER_BOARD:
        raise ValueError(f"opening must have {PICKS_PER_BOARD} picks")
    out = []
    for i, raw in enumerate(opening):
        if not isinstance(raw, dict):
            raise ValueError(f"opening[{i}] must be an object")
        node = int(raw["settlement"])
        road_raw = raw.get("road")
        if road_raw is None:
            raise ValueError(f"opening pick {i + 1}: road is required to save a master board")
        road = tuple(sorted(int(x) for x in road_raw))
        if len(road) != 2:
            raise ValueError(f"opening pick {i + 1}: road must be [a, b]")
        if node not in road:
            raise ValueError(f"opening pick {i + 1}: road {list(road)} must touch settlement {node}")
        out.append({"pick": i + 1, "settlement": node, "road": list(road)})
    return out


def normalize_progress(progress) -> dict:
    """Final-board pieces after the opening snake (plus any upgraded opens).

    build_order is the chronological settle/city sequence (global seq) so we can
    recover each player's building priorities from a master game.

    turns is an optional post-setup table-turn log: each entry is
    ``{turn, builds:[{kind,color,node|edge}, ...]}`` (empty builds = skipped turn).
    """
    if progress is None:
        return {"buildings": [], "roads": [], "build_order": [], "turns": []}
    if not isinstance(progress, dict):
        raise ValueError("progress must be an object")
    buildings = []
    seen_nodes: set[int] = set()
    for raw in progress.get("buildings") or []:
        node = int(raw["node"])
        color = str(raw["color"]).upper()
        kind = str(raw.get("kind", "settlement")).lower()
        if color not in PLAYER_COLORS:
            raise ValueError(f"bad building color {color}")
        if kind not in BUILDING_KINDS:
            raise ValueError(f"bad building kind {kind}")
        if node in seen_nodes:
            raise ValueError(f"duplicate building node {node}")
        seen_nodes.add(node)
        buildings.append({"node": node, "color": color, "kind": kind})
    roads = []
    seen_edges: set[tuple[int, int]] = set()
    for raw in progress.get("roads") or []:
        edge = tuple(sorted(int(x) for x in raw["edge"]))
        color = str(raw["color"]).upper()
        if color not in PLAYER_COLORS:
            raise ValueError(f"bad road color {color}")
        if len(edge) != 2:
            raise ValueError("road edge must be [a, b]")
        if edge in seen_edges:
            raise ValueError(f"duplicate road {edge}")
        seen_edges.add(edge)
        roads.append({"edge": list(edge), "color": color})
    build_order = []
    for i, raw in enumerate(progress.get("build_order") or []):
        if not isinstance(raw, dict):
            raise ValueError(f"build_order[{i}] must be an object")
        node = int(raw["node"])
        color = str(raw["color"]).upper()
        kind = str(raw.get("kind", "settlement")).lower()
        if color not in PLAYER_COLORS:
            raise ValueError(f"build_order[{i}]: bad color {color}")
        if kind not in BUILDING_KINDS:
            raise ValueError(f"build_order[{i}]: bad kind {kind}")
        seq = int(raw.get("seq", i + 1))
        build_order.append({"seq": seq, "color": color, "kind": kind, "node": node})
    turns = []
    seen_turns: set[int] = set()
    for i, raw in enumerate(progress.get("turns") or []):
        if not isinstance(raw, dict):
            raise ValueError(f"turns[{i}] must be an object")
        turn_n = int(raw["turn"])
        if turn_n < 1:
            raise ValueError(f"turns[{i}]: turn must be >= 1")
        if turn_n in seen_turns:
            raise ValueError(f"duplicate turn {turn_n}")
        seen_turns.add(turn_n)
        builds = []
        for j, b in enumerate(raw.get("builds") or []):
            if not isinstance(b, dict):
                raise ValueError(f"turns[{i}].builds[{j}] must be an object")
            kind = str(b.get("kind", "")).lower()
            color = str(b["color"]).upper()
            if color not in PLAYER_COLORS:
                raise ValueError(f"turns[{i}].builds[{j}]: bad color {color}")
            if kind == "road":
                edge = tuple(sorted(int(x) for x in b["edge"]))
                if len(edge) != 2:
                    raise ValueError(f"turns[{i}].builds[{j}]: road edge must be [a, b]")
                builds.append({"kind": "road", "edge": list(edge), "color": color})
            elif kind in BUILDING_KINDS:
                builds.append(
                    {"kind": kind, "node": int(b["node"]), "color": color}
                )
            else:
                raise ValueError(f"turns[{i}].builds[{j}]: bad kind {kind}")
        turns.append({"turn": turn_n, "builds": builds})
    turns.sort(key=lambda t: t["turn"])
    # When a turn log exists it is the chronology of truth. Rebuild midgame
    # settle/city steps from turns so a stale/hand-edited build_order cannot
    # disagree (e.g. S36 before S49 while turns show S49 first).
    if turns:
        open_part: list[dict] = []
        seen_open: set[int] = set()
        for e in build_order:
            if e["kind"] != "settlement":
                break
            if e["node"] in seen_open:
                continue
            open_part.append(
                {"color": e["color"], "kind": "settlement", "node": e["node"]}
            )
            seen_open.add(e["node"])
            if len(open_part) == 8:
                break
        mid: list[dict] = []
        for t in turns:
            for b in t["builds"]:
                if b["kind"] in BUILDING_KINDS:
                    mid.append(
                        {
                            "color": b["color"],
                            "kind": b["kind"],
                            "node": int(b["node"]),
                        }
                    )
        build_order = [
            {"seq": i + 1, **e} for i, e in enumerate(open_part + mid)
        ]
    return {
        "buildings": buildings,
        "roads": roads,
        "build_order": build_order,
        "turns": turns,
    }


def normalize_endgame(endgame, seat_colors: list[str]) -> dict:
    """Per-color end stats: knights, LA, LR, VP cards, total victory points, held dev cards."""
    if endgame is None:
        endgame = {}
    if not isinstance(endgame, dict):
        raise ValueError("endgame must be an object")
    out = {}
    for color in seat_colors:
        raw = endgame.get(color) or {}
        knights = int(raw.get("knights", 0) or 0)
        vp_cards = int(raw.get("vp_cards", 0) or 0)
        victory_points = int(raw.get("victory_points", 0) or 0)
        if knights < 0 or vp_cards < 0 or victory_points < 0:
            raise ValueError(f"{color}: stats cannot be negative")
        # Held development cards at the end. Missing or flagged unknown stays unknown
        # (old boards never recorded this).
        unknown = bool(raw.get("dev_cards_unknown", "dev_cards" not in raw or raw.get("dev_cards") is None))
        dev_cards = None
        if not unknown:
            dev_cards = int(raw.get("dev_cards", 0) or 0)
            if dev_cards < 0:
                raise ValueError(f"{color}: stats cannot be negative")
            if vp_cards > dev_cards:
                raise ValueError(f"{color}: VP cards ({vp_cards}) cannot exceed held dev cards ({dev_cards})")
        out[color] = {
            "knights": knights,
            "largest_army": bool(raw.get("largest_army", False)),
            "longest_road": bool(raw.get("longest_road", False)),
            "vp_cards": vp_cards,
            "victory_points": victory_points,
            "dev_cards": dev_cards,
            "dev_cards_unknown": unknown,
        }
    la = [c for c, s in out.items() if s["largest_army"]]
    lr = [c for c, s in out.items() if s["longest_road"]]
    if len(la) > 1:
        raise ValueError(f"at most one Largest Army holder, got {la}")
    if len(lr) > 1:
        raise ValueError(f"at most one Longest Road holder, got {lr}")
    return out


def _candidate_payload(c, *, human_node: int, master_node: int, tied: set[int]) -> dict:
    return {
        "node": c.node,
        "dots": c.dots,
        "tiles": c.tiles,
        "port": c.port,
        "win": round(c.stats.win_rate, 4),
        "score": round(c.stats.strength, 4),
        "games": c.stats.games,
        "avg_vp": round(c.stats.avg_vp, 2),
        "finalist": c.finalist,
        "tied": c.node in tied,
        "tags": list(c.tags),
        "human": c.node == human_node,
        "master": c.node == master_node,
    }


def save_human_case(
    *,
    tiles: list,
    ports: list,
    seats: list[str],
    settlements: list[int] | None = None,
    opening=None,
    progress=None,
    endgame=None,
    case_id: str | None = None,
    n_games: int | None = None,
    round1_games: int | None = None,
    round2_games: int | None = None,
    round2_top: int | None = None,
    picks: list | None = None,
    sim_picks: list[int] | None = None,
    partial: bool = False,
    games_done: int | None = None,
    checkpoint_every: int | None = None,
    resume_state: dict | None = None,
    persist: bool = True,
    history_path: Path | None = None,
    note: str | None = None,
) -> dict:
    """Persist a reloadable master board: map, opens+roads, mid/end game, optional sims."""
    if opening is None and settlements is not None:
        raise ValueError("opening with settlement+road for all 8 picks is required")
    opening_n = normalize_opening(opening, settlements)
    settle_nodes = [p["settlement"] for p in opening_n]
    seat_names = parse_seats(seats)
    placements = parse_port_placements(ports)
    if len(placements) != N_PORTS:
        raise ValueError(f"need exactly {N_PORTS} harbours placed, got {len(placements)}")
    map_ = rebuild_map(tiles, placements)
    game = game_with_seat_order(map_, seat_names)
    seat_order = game.state.colors
    seat_colors = [c.value for c in seat_order]

    # Validate opening line is legal in snake order with the recorded roads.
    probe = game.copy()
    for i, op in enumerate(opening_n):
        pick = i + 1
        color = seat_color(seat_order, pick)
        if probe.state.current_color() != color:
            raise RuntimeError(
                f"pick {pick}: expected {color.value}, current is {probe.state.current_color().value}"
            )
        apply_human_settlement(probe, op["settlement"], op["road"])
        op["color"] = color.value
        op["seat"] = seat_order.index(color) + 1
        op["player"] = seat_label(seat_order, color)

    progress_n = normalize_progress(progress)
    endgame_n = normalize_endgame(endgame, seat_colors)
    geo = board_geometry(map_)
    sim_pick_list = normalize_sim_picks(sim_picks) if sim_picks is not None else None
    entry = {
        "kind": "master_board_checkpoint" if partial else "master_board",
        "time": datetime.now().isoformat(timespec="seconds"),
        "id": case_id or datetime.now().strftime("%Y%m%d-%H%M%S"),
        "note": note or "",
        "partial": bool(partial),
        "n_games": n_games,
        "round1_games": round1_games,
        "round2_games": round2_games,
        "round2_top": round2_top,
        "sim_picks": sim_pick_list,
        "games_done": games_done,
        "checkpoint_every": checkpoint_every,
        "resume_state": resume_state,
        "seats": [seat_label(seat_order, c) for c in seat_order],
        "seat_colors": seat_colors,
        "tiles": [[t["resource"], t["number"]] for t in geo["tiles"]],
        "ports": ports_payload_from_map(map_),
        "nodes": node_info_for_map(map_),
        "opening": opening_n,
        "settlements": settle_nodes,
        "progress": progress_n,
        "endgame": endgame_n,
        "picks": picks or [],
        "geometry": geo,
    }
    if persist:
        path = history_path or HISTORY_PATH
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    return entry


def run_calibration(
    *,
    tiles: list,
    ports: list,
    seats: list[str],
    settlements: list[int] | None = None,
    opening=None,
    sim: Simulator,
    n_games: int = DEFAULT_GAMES,
    round1_games: int = DEFAULT_ROUND1_GAMES,
    round2_games: int = DEFAULT_ROUND2_GAMES,
    round2_top: int = DEFAULT_ROUND2_TOP,
    sim_picks=None,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    prior_picks: list | None = None,
    resume_state: dict | None = None,
    games_done_start: int = 0,
    n_candidates: int = 9,
    rng: random.Random | None = None,
    fixed_dice: bool = False,
    status: StatusFn | None = None,
    case_id: str | None = None,
    persist: bool = True,
    history_path: Path | None = None,
    progress=None,
    endgame=None,
    note: str | None = None,
) -> dict:
    """Sim selected snake picks with prior human settles locked.

    ``sim_picks`` (default all 1–8): only those picks run bots; others still place the
    recorded human settle+road so later picks see the right board.

    ``checkpoint_every``: append a partial save to jsonl every N playouts (0 disables).
    Also checkpoints after each finished selected pick.

    ``prior_picks`` / ``resume_state``: continue an interrupted run (skip finished picks;
    resume mid-pick stats/seeds from the last checkpoint).
    """
    status = status or (lambda _m: None)
    # fixed_dice: each pick replays the same games (seeded by case id + pick number), so runs
    # before and after a bot change are compared on the same dice.
    rng = rng or random.Random()
    round1_games = max(1, int(round1_games))
    round2_games = max(0, int(round2_games))
    round2_top = max(1, int(round2_top))
    checkpoint_every = max(0, int(checkpoint_every))
    n_games = round1_games + round2_games
    sim_pick_list = normalize_sim_picks(sim_picks)
    sim_pick_set = set(sim_pick_list)
    opening_n = normalize_opening(opening, settlements)
    # Sims may run with roads unknown (legacy); prefer recorded master roads.
    for op in opening_n:
        if op["road"] is None:
            raise ValueError("opening roads required for calibration (save master board with roads first)")

    seat_names = parse_seats(seats)
    placements = parse_port_placements(ports)
    if len(placements) != N_PORTS:
        raise ValueError(f"need exactly {N_PORTS} harbours placed, got {len(placements)}")
    map_ = rebuild_map(tiles, placements)
    game = game_with_seat_order(map_, seat_names)
    seat_order = game.state.colors
    geo = board_geometry(map_)
    progress_n = normalize_progress(progress)
    endgame_n = normalize_endgame(endgame, [c.value for c in seat_order])
    tiles_payload = [[t["resource"], t["number"]] for t in geo["tiles"]]
    ports_payload = ports_payload_from_map(map_)

    # Cheap legality walk before spending sim time.
    probe = game.copy()
    for i, op in enumerate(opening_n):
        pick = i + 1
        color = seat_color(seat_order, pick)
        if probe.state.current_color() != color:
            raise RuntimeError(
                f"pick {pick}: expected {color.value}, current is {probe.state.current_color().value}"
            )
        apply_human_settlement(probe, op["settlement"], op["road"])

    picks: list[dict] = []
    done_pick_nums: set[int] = set()
    for row in prior_picks or []:
        if isinstance(row, dict) and "pick" in row:
            picks.append(row)
            done_pick_nums.add(int(row["pick"]))

    games_done = max(0, int(games_done_start or 0))
    if not games_done and isinstance(resume_state, dict):
        games_done = max(0, int(resume_state.get("games_done_total") or 0))
    active_resume = dict(resume_state) if isinstance(resume_state, dict) and resume_state.get("pick") else None
    current_resume: dict | None = active_resume
    last_checkpoint_at = (games_done // checkpoint_every) * checkpoint_every if checkpoint_every else 0

    def persist_snapshot(*, partial: bool, label: str, resume: dict | None) -> None:
        if not persist:
            return
        save_human_case(
            tiles=tiles_payload,
            ports=ports_payload,
            seats=seat_names,
            opening=opening_n,
            progress=progress_n,
            endgame=endgame_n,
            case_id=case_id,
            n_games=n_games,
            round1_games=round1_games,
            round2_games=round2_games,
            round2_top=round2_top,
            picks=list(picks),
            sim_picks=sim_pick_list,
            partial=partial,
            games_done=games_done,
            checkpoint_every=checkpoint_every,
            resume_state=resume,
            persist=True,
            history_path=history_path,
            note=(f"{note} · {label}" if note else label) if partial else note,
        )

    def on_playouts(n_in_pick: int, snapshot: dict, before_pick: int) -> None:
        nonlocal games_done, last_checkpoint_at, current_resume
        games_done = before_pick + n_in_pick
        snap = dict(snapshot)
        snap["games_done_total"] = games_done
        current_resume = snap
        if checkpoint_every <= 0:
            return
        while games_done - last_checkpoint_at >= checkpoint_every:
            last_checkpoint_at += checkpoint_every
            status(f"checkpoint @ {last_checkpoint_at} games (resumable)")
            persist_snapshot(
                partial=True,
                label=f"checkpoint {last_checkpoint_at} games",
                resume=current_resume,
            )

    for i, op in enumerate(opening_n):
        pick = i + 1
        human_node = op["settlement"]
        color = seat_color(seat_order, pick)
        legal = legal_settlements(game)
        if human_node not in legal:
            raise ValueError(
                f"pick {pick} ({seat_label(seat_order, color)}): "
                f"human node {human_node} not legal; legal={legal}"
            )

        if pick not in sim_pick_set:
            status(f"pick {pick}/{PICKS_PER_BOARD}: skip sim (place human {human_node})")
            apply_human_settlement(game, human_node, op["road"])
            continue

        if pick in done_pick_nums:
            status(f"pick {pick}/{PICKS_PER_BOARD}: already done — skip sim, place human {human_node}")
            apply_human_settlement(game, human_node, op["road"])
            if active_resume and int(active_resume.get("pick", -1)) == pick:
                active_resume = None
                current_resume = None
            continue

        def pick_status(msg: str, pick=pick) -> None:
            status(f"pick {pick}/{PICKS_PER_BOARD}: {msg}")

        pick_resume = active_resume if active_resume and int(active_resume.get("pick", -1)) == pick else None
        already_in_pick = count_resume_playouts(pick_resume) if pick_resume else 0
        before_pick = max(0, games_done - already_in_pick)
        if pick_resume:
            status(
                f"pick {pick}/{PICKS_PER_BOARD}: resuming "
                f"({already_in_pick} playouts kept, human node {human_node})"
            )
        else:
            status(f"pick {pick}/{PICKS_PER_BOARD}: preparing shortlist (human node {human_node})")
        # Score the recorded human settle+road together; other shortlist nodes still
        # choose their own bot road after settling.
        human_force_roads = {human_node: op["road"]} if op.get("road") is not None else None
        rec = recommend_pick(
            game,
            sim,
            pick_number=pick,
            n_candidates=n_candidates,
            n_games=n_games,
            round1_games=round1_games,
            round2_games=round2_games,
            round2_top=round2_top,
            rng=random.Random(f"calibrate|{case_id or ''}|pick {pick}") if fixed_dice else rng,
            status=pick_status,
            force_nodes=[human_node],
            force_roads=human_force_roads,
            resume_state=pick_resume,
            on_playouts=lambda n, snap, before=before_pick: on_playouts(n, snap, before),
        )
        active_resume = None
        current_resume = None
        tied = set(rec.tied) | {rec.settlement}
        candidates = [
            _candidate_payload(c, human_node=human_node, master_node=rec.settlement, tied=tied)
            for c in rec.candidates
        ]
        human_row = next(c for c in candidates if c["human"])
        human_rank = next(i + 1 for i, c in enumerate(candidates) if c["human"])
        road = apply_human_settlement(game, human_node, op["road"])
        picks.append(
            {
                "pick": pick,
                "seat": seat_order.index(color) + 1,
                "color": color.value,
                "player": seat_label(seat_order, color),
                "player_color": PLAYER_COLORS[color.value],
                "human_node": human_node,
                "human_rank": human_rank,
                "human_score": human_row["score"],
                "human_win": human_row["win"],
                "human_games": human_row["games"],
                "master_node": rec.settlement,
                "master_score": round(next(c.stats.strength for c in rec.candidates if c.node == rec.settlement), 4),
                "master_win": round(next(c.stats.win_rate for c in rec.candidates if c.node == rec.settlement), 4),
                "human_road": list(op["road"]),
                "human_road_used": list(road),
                "candidates": candidates,
            }
        )
        done_pick_nums.add(pick)
        # Always keep completed-pick results even if mid-run crash comes later.
        persist_snapshot(partial=True, label=f"after pick {pick}", resume=None)

    return save_human_case(
        tiles=tiles_payload,
        ports=ports_payload,
        seats=seat_names,
        opening=opening_n,
        progress=progress_n,
        endgame=endgame_n,
        case_id=case_id,
        n_games=n_games,
        round1_games=round1_games,
        round2_games=round2_games,
        round2_top=round2_top,
        picks=picks,
        sim_picks=sim_pick_list,
        partial=False,
        games_done=games_done,
        checkpoint_every=checkpoint_every,
        resume_state=None,
        persist=persist,
        history_path=history_path,
        note=note,
    )


class Calibrator:
    """Background runner shared by the trainer HTTP server."""

    def __init__(
        self,
        sim: Simulator,
        *,
        n_games: int = DEFAULT_GAMES,
        n_candidates: int = 9,
        planner=None,
        round1_games: int = DEFAULT_ROUND1_GAMES,
        round2_games: int = DEFAULT_ROUND2_GAMES,
        round2_top: int = DEFAULT_ROUND2_TOP,
    ):
        self.sim = sim
        self.n_games = n_games
        self.n_candidates = n_candidates
        self.round1_games = round1_games
        self.round2_games = round2_games
        self.round2_top = round2_top
        self.planner = planner
        self.lock = threading.Lock()
        self.state: dict = {"status": "idle"}

    def status(self) -> dict:
        with self.lock:
            return dict(self.state)

    def start(self, body: dict) -> dict:
        with self.lock:
            if self.state.get("status") == "running":
                return dict(self.state)
            try:
                tiles = body["tiles"]
                ports = body["ports"]
                seats = body["seats"]
                opening = body.get("opening")
                settlements = body.get("settlements")
                round1_games = int(body.get("round1_games", self.round1_games))
                round2_games = int(body.get("round2_games", self.round2_games))
                round2_top = int(body.get("round2_top", self.round2_top))
                # Legacy single "games" → treat as round1 only (smoke tests).
                if "round1_games" not in body and "games" in body:
                    round1_games = int(body["games"])
                    round2_games = int(body.get("round2_games", 0))
                if round1_games < 1:
                    raise ValueError("round1_games must be >= 1")
                if round2_games < 0:
                    raise ValueError("round2_games must be >= 0")
                if round2_top < 1:
                    raise ValueError("round2_top must be >= 1")
                sim_picks = normalize_sim_picks(body.get("sim_picks"))
                checkpoint_every = int(body.get("checkpoint_every", DEFAULT_CHECKPOINT_EVERY))
                if checkpoint_every < 0:
                    raise ValueError("checkpoint_every must be >= 0")
                prior_picks = body.get("prior_picks") or []
                if prior_picks and not isinstance(prior_picks, list):
                    raise ValueError("prior_picks must be a list")
                resume_state = body.get("resume_state")
                if resume_state is not None and not isinstance(resume_state, dict):
                    raise ValueError("resume_state must be an object")
                games_done_start = int(body.get("games_done") or 0)
                case_id = body.get("id")
                note = body.get("note")
                progress = body.get("progress")
                endgame = body.get("endgame")
                seat_names = parse_seats(seats)
                opening_n = normalize_opening(opening, settlements)
                placements = parse_port_placements(ports)
                if len(placements) != N_PORTS:
                    raise ValueError(f"need exactly {N_PORTS} harbours placed, got {len(placements)}")
                rebuild_map(tiles, placements)
                normalize_progress(progress)
                normalize_endgame(endgame, seat_names)
                ports = placements
            except Exception as exc:  # noqa: BLE001
                return {"status": "error", "error": str(exc)}

            self.state = {
                "status": "running",
                "message": "starting",
                "pick": 0,
                "result": None,
            }

        # Free the shared sim pool from background trainer precompute.
        if self.planner is not None:
            try:
                self.planner.pause()
            except Exception:
                pass

        def work() -> None:
            try:
                def on_status(msg: str) -> None:
                    with self.lock:
                        if self.state.get("status") == "running":
                            self.state["message"] = msg
                            if msg.startswith("pick "):
                                try:
                                    self.state["pick"] = int(msg.split("/", 1)[0].split()[1])
                                except (IndexError, ValueError):
                                    pass

                result = run_calibration(
                    tiles=tiles,
                    ports=ports,
                    seats=seats,
                    opening=opening_n,
                    sim=self.sim,
                    round1_games=round1_games,
                    round2_games=round2_games,
                    round2_top=round2_top,
                    sim_picks=sim_picks,
                    checkpoint_every=checkpoint_every,
                    prior_picks=prior_picks,
                    resume_state=resume_state,
                    games_done_start=games_done_start,
                    n_candidates=self.n_candidates,
                    status=on_status,
                    case_id=case_id,
                    persist=True,
                    progress=progress,
                    endgame=endgame,
                    note=note,
                )
                with self.lock:
                    self.state = {"status": "ready", "message": "done", "pick": 8, "result": result}
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.state = {"status": "error", "error": str(exc), "message": str(exc)}
            finally:
                if self.planner is not None:
                    try:
                        self.planner.resume()
                    except Exception:
                        pass

        threading.Thread(target=work, daemon=True).start()
        return self.status()

    def save_case(self, body: dict) -> dict:
        """Save a reloadable master board (map, opens+roads, progress, endgame)."""
        try:
            entry = save_human_case(
                tiles=body["tiles"],
                ports=body["ports"],
                seats=body["seats"],
                opening=body.get("opening"),
                settlements=body.get("settlements"),
                progress=body.get("progress"),
                endgame=body.get("endgame"),
                case_id=body.get("id"),
                note=body.get("note"),
                n_games=None,
                picks=[],
                persist=True,
            )
            return {"ok": True, "id": entry["id"], "path": str(HISTORY_PATH), "entry": entry}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)}

    def load_case(self, case_id: str) -> dict:
        """Return the latest saved entry with this id (full payload for UI restore)."""
        found = None
        for entry in self._iter_entries():
            if entry.get("id") == case_id:
                found = entry
        if found is None:
            return {"ok": False, "error": f"case not found: {case_id}"}
        return {"ok": True, "entry": found}

    def _iter_entries(self):
        for path in (HISTORY_PATH, LEGACY_HISTORY_PATH):
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue

    def load_history(self, limit: int = 30) -> list[dict]:
        rows = []
        seen = set()
        for entry in reversed(list(self._iter_entries())):
            cid = entry.get("id")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            progress = entry.get("progress") or {}
            opening = entry.get("opening") or []
            rows.append(
                {
                    "id": cid,
                    "time": entry.get("time"),
                    "note": entry.get("note") or "",
                    "n_games": entry.get("n_games"),
                    "seats": entry.get("seats"),
                    "settlements": entry.get("settlements"),
                    "opening_roads": sum(1 for o in opening if o.get("road")),
                    "buildings": len(progress.get("buildings") or []),
                    "roads": len(progress.get("roads") or []),
                    "build_order": len(progress.get("build_order") or []),
                    "turns": len(progress.get("turns") or []),
                    "has_endgame": bool(entry.get("endgame")),
                    "sim_picks": len(entry.get("picks") or []),
                    "sim_pick_nums": entry.get("sim_picks"),
                    "partial": bool(entry.get("partial")),
                    "games_done": entry.get("games_done"),
                }
            )
            if len(rows) >= limit:
                break
        return rows
