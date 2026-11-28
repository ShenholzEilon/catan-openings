"""Local web server for the interactive master placement trainer."""

from __future__ import annotations

import json
import threading
from collections import Counter
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .board import build_port_map
from .explain import build_result, seat_label
from .html_board import PLAYER_COLORS, board_geometry
from .master import (
    RESOURCE_ORDER,
    game_after_settlement,
    legal_roads,
    legal_settlements,
    node_dots,
    node_tiles_text,
    own_settlements,
    resource_supply,
    scarce_resources,
)
from .end_boards import sample_master_wins, write_end_boards_html
from .planner import PICKS_PER_BOARD, Planner, seat_color
from .simulate import PlayoutStats, Simulator

STATIC_DIR = Path(__file__).parent / "static"
HISTORY_PATH = Path(__file__).resolve().parents[1] / "trainer_history.jsonl"
END_BOARDS_PATH = STATIC_DIR / "end_boards_latest.html"


def _sim_summary(stats: PlayoutStats) -> dict:
    """What the simulation saw for one corner: who won, setups, and compact finish path."""
    details = list(stats.details.values())
    winners = Counter(d.winner for d in details)
    setups = Counter(json.dumps(d.setup, sort_keys=True) for d in details)
    roads = Counter("-".join(map(str, d.road)) if d.road else "none" for d in details)
    expansions = Counter(str(d.expansion) if d.expansion is not None else "none" for d in details)
    n = len(details) or 1
    finish = {
        "avg_cities": round(sum(d.cities for d in details) / n, 2),
        "avg_settlements": round(sum(d.settlements for d in details) / n, 2),
        "longest_road_rate": round(sum(d.longest_road for d in details) / n, 2),
        "largest_army_rate": round(sum(d.largest_army for d in details) / n, 2),
        "avg_vp_cards": round(sum(d.vp_cards for d in details) / n, 2),
    }
    return {
        "games": stats.games,
        "score": round(stats.strength, 3),
        "winners": dict(winners),
        "setups": [{"count": k, "settlements": json.loads(s)} for s, k in setups.most_common(3)],
        "roads": dict(roads.most_common(3)),
        "first_new_settlement": dict(expansions.most_common(5)),
        "finish": finish,
    }


def _analysis(rec, user_node: int | None, user_stats: PlayoutStats | None) -> dict:
    out = {
        "color": rec.color.value,
        "corners": {str(c.node): _sim_summary(c.stats) for c in rec.candidates},
        "chosen_road": list(rec.road),
        "roads_tested": [
            {"road": list(edge), "games": s.games, "win": s.win_rate, "score": round(s.strength, 3)}
            for edge, s in rec.road_tested.items()
        ],
        "projection": {
            "runs": rec.outlook.runs,
            "open_after": rec.outlook.open_after,
            "open_at_next": rec.outlook.open_at_next,
            "opponent_settlements": [sorted(s) for s in rec.outlook.opponent_settlements],
        },
        "strategies": rec.strategies,
    }
    if user_node is not None and user_stats is not None:
        out["corners"][str(user_node)] = _sim_summary(user_stats)
    return out


def _placements(game) -> tuple[list[dict], list[dict]]:
    board = game.state.board
    buildings = [
        {"node": n, "color": PLAYER_COLORS[c.value]} for n, (c, _kind) in board.buildings.items()
    ]
    roads = {}
    for edge, c in board.roads.items():
        roads.setdefault(tuple(sorted(edge)), PLAYER_COLORS[c.value])
    return buildings, [{"edge": list(e), "color": col} for e, col in roads.items()]


class Trainer:
    def __init__(self, planner: Planner, quick_sim: Simulator):
        self.planner = planner
        self.quick_sim = quick_sim
        self.lock = threading.Lock()
        self.board_idx = 0
        self.pick = 1
        self.phase = "guess"
        self.guesses: dict[int, tuple[int | None, tuple[int, int] | None]] = {}
        self.user_stats: dict[int, PlayoutStats | None] = {}
        self.eval_started: set[int] = set()
        self.user_progress: dict[int, tuple[int, int]] = {}
        self.scored: set[int] = set()
        self.logged: set[tuple[int, int]] = set()
        self.score = {"points": 0, "max": 0, "exact": 0, "close": 0, "roads": 0}
        self._geometry_cache: dict[int, dict] = {}
        # Background "5 master wins" end-board sample for the current reveal.
        self.endboards: dict = {"status": "idle"}

    def _plan(self):
        self.planner.ensure_started()
        return self.planner.boards.get(self.board_idx)

    def state(self) -> dict:
        plan = self._plan()
        if plan is None:
            return {"ready": False, "status": "generating board"}
        map_ = plan.map_
        if self.board_idx not in self._geometry_cache:
            geo = board_geometry(map_)
            port_map = build_port_map(map_)
            geo["node_info"] = {
                str(n): {
                    "tiles": node_tiles_text(map_, n),
                    "dots": node_dots(map_, n),
                    "port": port_map.get(n),
                }
                for n in map(int, geo["nodes"])
            }
            self._geometry_cache[self.board_idx] = geo
        supply = resource_supply(map_)
        seats = [
            {"label": seat_label(plan.seat_order, c), "color": PLAYER_COLORS[c.value]}
            for c in plan.seat_order
        ]
        out = {
            "ready": True,
            "board_number": self.board_idx + 1,
            "geometry": self._geometry_cache[self.board_idx],
            "seats": seats,
            "supply": {r: supply[r] for r in RESOURCE_ORDER},
            "scarce": scarce_resources(supply),
            "phase": self.phase,
            "pick": self.pick,
            "score": self.score,
        }
        if self.phase == "summary":
            plan_final = plan.final_game
            if plan_final is None:
                return {"ready": False, "status": plan.status}
            out["buildings"], out["roads"] = _placements(plan_final)
            out["summary"] = []
            for c in plan.seat_order:
                nodes = own_settlements(plan_final, c)
                homes = " | ".join(f"node {n}: {node_tiles_text(map_, n)}" for n in nodes)
                total = sum(node_dots(map_, n) for n in nodes)
                out["summary"].append(f"{seat_label(plan.seat_order, c)}: {homes} ({total} dots)")
            return out

        color = seat_color(plan.seat_order, self.pick)
        before = plan.before_games[self.pick - 1] if len(plan.before_games) >= self.pick else None
        if before is None:
            return {"ready": False, "status": plan.status}
        out["buildings"], out["roads"] = _placements(before)
        out["player"] = seat_label(plan.seat_order, color)
        out["player_color"] = PLAYER_COLORS[color.value]
        out["round"] = 1 if self.pick <= 4 else 2
        out["legal"] = legal_settlements(before)
        guess = self.guesses.get(self.pick)
        out["guess"] = {"node": guess[0], "road": list(guess[1]) if guess and guess[1] else None} if guess else None
        return out

    def roads(self, node: int) -> dict:
        plan = self._plan()
        before = plan.before_games[self.pick - 1]
        return {"roads": [list(e) for e in legal_roads(before, node)]}

    def guess(self, node: int | None, road: list[int] | None) -> dict:
        with self.lock:
            plan = self._plan()
            before = plan.before_games[self.pick - 1]
            if node is not None:
                if node not in legal_settlements(before):
                    return {"error": "illegal settlement"}
                if road is None or tuple(sorted(road)) not in legal_roads(before, node):
                    return {"error": "illegal road"}
            self.guesses[self.pick] = (node, tuple(sorted(road)) if road else None)
            self.phase = "result"
            return {"ok": True}

    def _start_user_eval(self, pick: int, before, rec, node: int, known: PlayoutStats | None) -> None:
        """Play the user's corner on every dice seed the master pick played, reusing games already done."""
        self.eval_started.add(pick)
        self.user_stats[pick] = None
        stats = PlayoutStats()
        if known is not None:
            stats.merge(PlayoutStats(known.wins, known.vp_total, known.games, dict(known.per_seed), dict(known.details)))
        missing = [s for s in rec.seeds if s not in stats.per_seed]
        self.user_progress[pick] = (0, len(missing))

        def progress(done: int, total: int) -> None:
            self.user_progress[pick] = (done, total)

        def work():
            if missing:
                g = game_after_settlement(before, node)
                stats.merge(self.quick_sim.evaluate({node: g}, rec.color, missing, progress)[node])
            with self.lock:
                self.user_stats[pick] = stats

        threading.Thread(target=work, daemon=True).start()

    def result(self) -> dict:
        with self.lock:
            plan = self._plan()
            pick = self.pick
            if len(plan.recs) < pick:
                return {"ready": False, "status": f"master is thinking: {plan.status}"}
            rec = plan.recs[pick - 1]
            before = plan.before_games[pick - 1]
            node, road = self.guesses.get(pick, (None, None))
            stats_by_node = {c.node: c.stats for c in rec.candidates}
            user_stats = None
            if node is not None and node != rec.settlement:
                if pick not in self.eval_started:
                    self._start_user_eval(pick, before, rec, node, stats_by_node.get(node))
                user_stats = self.user_stats.get(pick)
                if user_stats is None:
                    done, total = self.user_progress.get(pick, (0, 0))
                    reused = len(rec.seeds) - total
                    status = f"playing your corner (node {node}) on the master's {len(rec.seeds)} games: {done}/{total} done"
                    if reused:
                        status += f" ({reused} already played while testing it)"
                    return {"ready": False, "status": status}

        result = build_result(
            game=before,
            seat_order=plan.seat_order,
            rec=rec,
            user_node=node,
            user_road=road,
            user_stats=user_stats,
        )
        with self.lock:
            if pick not in self.scored and node is not None:
                self.scored.add(pick)
                v = result["verdict"]
                self.score["max"] += 3 if v["road"] else 2
                if v["settlement"] == "exact":
                    self.score["exact"] += 1
                    self.score["points"] += 2
                elif v["settlement"] == "close":
                    self.score["close"] += 1
                    self.score["points"] += 1
                if v["road"] == "exact":
                    self.score["roads"] += 1
                    self.score["points"] += 1
            if (self.board_idx, pick) not in self.logged:
                self.logged.add((self.board_idx, pick))
                self._log(plan, pick, before, result, _analysis(rec, node, user_stats))
        result["score"] = self.score
        result["pick"] = pick
        return result

    def _log(self, plan, pick: int, before, result: dict, analysis: dict) -> None:
        geo = board_geometry(plan.map_)
        buildings, roads = _placements(before)
        entry = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "board": self.board_idx + 1,
            "pick": pick,
            "seats": [seat_label(plan.seat_order, c) for c in plan.seat_order],
            "tiles": [[t["resource"], t["number"]] for t in geo["tiles"]],
            "ports": [p["label"] for p in geo["ports"]],
            "nodes": self._geometry_cache.get(self.board_idx, {}).get("node_info"),
            "buildings_before": buildings,
            "roads_before": roads,
            "result": result,
            "analysis": analysis,
        }
        with HISTORY_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

    def next(self) -> dict:
        with self.lock:
            if self.pick < PICKS_PER_BOARD:
                self.pick += 1
                self.phase = "guess"
            else:
                self.phase = "summary"
            self.endboards = {"status": "idle"}
        return {"ok": True}

    def new_board(self) -> dict:
        with self.lock:
            self.board_idx += 1
            self.pick = 1
            self.phase = "guess"
            self.guesses.clear()
            self.user_stats.clear()
            self.eval_started.clear()
            self.user_progress.clear()
            self.scored.clear()
            self.endboards = {"status": "idle"}
        self.planner.advance_to(self.board_idx)
        return {"ok": True}

    def endboards_status(self) -> dict:
        with self.lock:
            return dict(self.endboards)

    def endboards_start(self) -> dict:
        """Replay until 5 picking-seat wins; write HTML under static/."""
        with self.lock:
            if self.endboards.get("status") == "running":
                return dict(self.endboards)
            plan = self._plan()
            pick = self.pick
            if plan is None or len(plan.recs) < pick:
                return {"status": "error", "error": "master pick not ready yet"}
            if self.phase != "result":
                return {"status": "error", "error": "reveal the master pick first"}
            rec = plan.recs[pick - 1]
            before = plan.before_games[pick - 1].copy()
            color = rec.color
            settlement = rec.settlement
            road = tuple(rec.road)
            self.endboards = {
                "status": "running",
                "wins": 0,
                "tried": 0,
                "need": 5,
                "url": None,
            }

        def progress(wins: int, tried: int, need: int) -> None:
            with self.lock:
                if self.endboards.get("status") == "running":
                    self.endboards.update({"wins": wins, "tried": tried, "need": need})

        def work() -> None:
            try:
                payload = sample_master_wins(
                    before,
                    color,
                    settlement,
                    road,
                    n_wins=5,
                    progress=progress,
                )
                write_end_boards_html(payload, END_BOARDS_PATH)
                with self.lock:
                    self.endboards = {
                        "status": "ready",
                        "wins": payload["wins"],
                        "tried": payload["tried"],
                        "need": 5,
                        "url": "/end_boards_latest.html",
                        "settlement": payload["settlement"],
                        "road": payload["road"],
                    }
            except Exception as exc:  # noqa: BLE001 — surface to UI
                with self.lock:
                    self.endboards = {"status": "error", "error": str(exc)}

        threading.Thread(target=work, daemon=True).start()
        with self.lock:
            return dict(self.endboards)


def make_handler(trainer: Trainer, calibrator=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data: dict) -> None:
            self._send(200, json.dumps(data).encode("utf-8"), "application/json")

        def do_GET(self) -> None:
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                self._send(200, (STATIC_DIR / "trainer.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/calibrate":
                self._send(200, (STATIC_DIR / "calibrate.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json(trainer.state())
            elif url.path == "/api/roads":
                node = int(parse_qs(url.query)["node"][0])
                self._json(trainer.roads(node))
            elif url.path == "/api/result":
                self._json(trainer.result())
            elif url.path == "/api/endboards":
                self._json(trainer.endboards_status())
            elif url.path == "/end_boards_latest.html":
                if END_BOARDS_PATH.is_file():
                    self._send(
                        200,
                        END_BOARDS_PATH.read_bytes(),
                        "text/html; charset=utf-8",
                    )
                else:
                    self._send(404, b"not generated yet", "text/plain")
            elif url.path == "/api/calibrate/status":
                if calibrator is None:
                    self._json({"status": "error", "error": "calibrator not enabled"})
                else:
                    self._json(calibrator.status())
            elif url.path == "/api/calibrate/history":
                if calibrator is None:
                    self._json({"cases": []})
                else:
                    self._json({"cases": calibrator.load_history()})
            elif url.path == "/api/calibrate/case":
                if calibrator is None:
                    self._json({"ok": False, "error": "calibrator not enabled"})
                else:
                    case_id = (parse_qs(url.query).get("id") or [""])[0]
                    self._json(calibrator.load_case(case_id))
            elif url.path == "/api/calibrate/template":
                from .human_board import blank_template_board

                self._json(blank_template_board())
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0) or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/guess":
                self._json(trainer.guess(body.get("node"), body.get("road")))
            elif self.path == "/api/next":
                self._json(trainer.next())
            elif self.path == "/api/new":
                self._json(trainer.new_board())
            elif self.path == "/api/endboards":
                self._json(trainer.endboards_start())
            elif self.path == "/api/calibrate/preview":
                self._json(_calibrate_preview(body))
            elif self.path == "/api/calibrate/run":
                if calibrator is None:
                    self._json({"status": "error", "error": "calibrator not enabled"})
                else:
                    self._json(calibrator.start(body))
            elif self.path == "/api/calibrate/save":
                if calibrator is None:
                    self._json({"ok": False, "error": "calibrator not enabled"})
                else:
                    self._json(calibrator.save_case(body))
            else:
                self._send(404, b"not found", "text/plain")

    return Handler


def _calibrate_preview(body: dict) -> dict:
    """Validate tiles/ports/seats and return geometry for the entry UI."""
    try:
        from .board import build_port_map
        from .human_board import (
            harbor_slots_geometry,
            node_info_for_map,
            parse_seats,
            ports_payload_from_map,
            rebuild_map,
        )
        from .master import node_dots, node_tiles_text

        seats = parse_seats(body.get("seats") or ["RED", "BLUE", "WHITE", "ORANGE"])
        map_ = rebuild_map(body["tiles"], body["ports"])
        geo = board_geometry(map_)
        port_map = build_port_map(map_)
        geo["node_info"] = {
            str(n): {
                "tiles": node_tiles_text(map_, n),
                "dots": node_dots(map_, n),
                "port": port_map.get(n),
            }
            for n in map(int, geo["nodes"])
        }
        return {
            "ok": True,
            "geometry": geo,
            "nodes": node_info_for_map(map_),
            "seats": seats,
            "tiles": [[t["resource"], t["number"]] for t in geo["tiles"]],
            "ports": ports_payload_from_map(map_),
            "harbor_slots": harbor_slots_geometry(),
        }
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": str(exc)}


def serve(trainer: Trainer, port: int, calibrator=None) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(trainer, calibrator))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
