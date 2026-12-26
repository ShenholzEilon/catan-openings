"""Headless human-line calibration (local, GitHub Actions, Colab/Kaggle).

Examples:
  # Fresh run: picks 1+8, 100/400, checkpoint every 500
  python calibrate_cli.py --case-id "World cup 2025" --sim-picks 1,8 \\
      --round1 100 --round2 400 --checkpoint-every 500 --workers 2

  # Resume latest checkpoint for that case
  python calibrate_cli.py --case-id "World cup 2025" --resume --workers 2

  # From an exported board JSON (Actions / Colab)
  python calibrate_cli.py --board-json exports/world_cup_2025_board.json --sim-picks 1,8

See actions_calibrate.md for the GitHub Actions workflow.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from catan_openings.calibrate import (
    DEFAULT_CHECKPOINT_EVERY,
    DEFAULT_ROUND1_GAMES,
    DEFAULT_ROUND2_GAMES,
    HISTORY_PATH,
    load_latest_case,
    run_calibration,
)
from catan_openings.simulate import Simulator, default_sim_workers, reap_orphan_pool_workers


def _parse_picks(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _export_board(entry: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {
        "id": entry.get("id"),
        "note": entry.get("note") or "",
        "tiles": entry["tiles"],
        "ports": entry["ports"],
        "seats": entry.get("seat_colors") or entry.get("seats"),
        "seat_colors": entry.get("seat_colors"),
        "opening": entry["opening"],
        "settlements": entry.get("settlements"),
        "progress": entry.get("progress") or {"buildings": [], "roads": [], "build_order": []},
        "endgame": entry.get("endgame") or {},
    }
    # seats may be labels like "P1 (ORANGE)" — prefer seat_colors
    if slim.get("seat_colors") and len(slim["seat_colors"]) == 4:
        slim["seats"] = slim["seat_colors"]
    path.write_text(json.dumps(slim, indent=2), encoding="utf-8")
    print(f"Wrote board export -> {path}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--case-id", default=None, help="Case id in master_boards.jsonl")
    p.add_argument("--board-json", type=Path, default=None, help="Standalone board JSON (Colab upload)")
    p.add_argument("--history", type=Path, default=HISTORY_PATH, help="jsonl history path")
    p.add_argument("--out", type=Path, default=None, help="Output jsonl (default: <history> or ./calibrate_out.jsonl)")
    p.add_argument("--export-board", type=Path, default=None, help="Only export board JSON and exit")
    p.add_argument("--sim-picks", default="1,8", help="Comma picks to sim (default 1,8)")
    p.add_argument("--round1", type=int, default=DEFAULT_ROUND1_GAMES)
    p.add_argument("--round2", type=int, default=DEFAULT_ROUND2_GAMES)
    p.add_argument("--round2-top", type=int, default=4)
    p.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    p.add_argument("--workers", type=int, default=None, help="Process pool size (Colab: try 2)")
    p.add_argument("--resume", action="store_true", help="Continue from latest checkpoint for this case")
    p.add_argument("--note", default=None)
    p.add_argument(
        "--fixed-dice",
        action="store_true",
        help="Same dice per case+pick every run (compare bot changes); default is fresh random dice",
    )
    args = p.parse_args(argv)

    if args.board_json:
        entry = json.loads(args.board_json.read_text(encoding="utf-8"))
        case_id = entry.get("id") or args.case_id or "board"
    elif args.case_id:
        found = load_latest_case(args.case_id, history_path=args.history, prefer_resume=args.resume)
        if found is None:
            print(f"Case not found: {args.case_id}", file=sys.stderr)
            return 1
        entry = found
        case_id = args.case_id
    else:
        print("Provide --case-id or --board-json", file=sys.stderr)
        return 1

    if args.export_board:
        _export_board(entry, args.export_board)
        return 0

    out_path = args.out
    if out_path is None:
        out_path = Path("calibrate_out.jsonl") if args.board_json else Path(args.history)

    seats = entry.get("seat_colors") or entry.get("seats")
    if not seats or len(seats) != 4:
        print("Board entry missing seat_colors / seats", file=sys.stderr)
        return 1
    # If seats are "P1 (ORANGE)" labels, extract colors
    if isinstance(seats[0], str) and "(" in seats[0]:
        import re

        colors = []
        for s in seats:
            m = re.search(r"\(([^)]+)\)", s)
            colors.append(m.group(1) if m else s)
        seats = colors

    prior_picks = []
    resume_state = None
    games_done_start = 0
    if args.resume:
        prior_picks = list(entry.get("picks") or [])
        resume_state = entry.get("resume_state")
        games_done_start = int(entry.get("games_done") or 0)
        print(
            f"Resume: {len(prior_picks)} finished pick(s), "
            f"mid-pick={'yes' if resume_state else 'no'}, games_done={games_done_start}"
        )
    else:
        print("Fresh run (ignoring any old sim picks on this board)")

    sim_picks = _parse_picks(args.sim_picks) or [1, 8]
    workers = args.workers if args.workers is not None else min(2, default_sim_workers())
    reap_orphan_pool_workers(aggressive=True)
    sim = Simulator(workers=workers)

    def status(msg: str) -> None:
        print(msg, flush=True)

    print(
        f"Case {case_id!r} · picks {sim_picks} · round1={args.round1} round2={args.round2} "
        f"· checkpoint every {args.checkpoint_every} · workers={workers}"
    )
    print(f"Writing to {out_path}")

    from catan_openings import simulate

    print(
        f"Bot strategies: tested={simulate.PLAYER_CLS.__name__} "
        f"({simulate.PLAYER_CLS.LABEL}), opponents={simulate.OPPONENT_CLS.__name__} "
        f"({simulate.OPPONENT_CLS.LABEL})",
        flush=True,
    )

    try:
        result = run_calibration(
            tiles=entry["tiles"],
            ports=entry["ports"],
            seats=seats,
            opening=entry["opening"],
            settlements=entry.get("settlements"),
            progress=entry.get("progress"),
            endgame=entry.get("endgame"),
            sim=sim,
            round1_games=args.round1,
            round2_games=args.round2,
            round2_top=args.round2_top,
            sim_picks=sim_picks,
            checkpoint_every=args.checkpoint_every,
            prior_picks=prior_picks,
            resume_state=resume_state,
            games_done_start=games_done_start,
            case_id=case_id,
            fixed_dice=args.fixed_dice,
            note=args.note or entry.get("note") or "cli calibrate",
            persist=True,
            history_path=out_path,
            status=status,
        )
    finally:
        sim.close()
        reap_orphan_pool_workers(aggressive=True)

    print(
        f"Done · id={result.get('id')} · picks={len(result.get('picks') or [])} "
        f"· games_done={result.get('games_done')} · partial={result.get('partial')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
