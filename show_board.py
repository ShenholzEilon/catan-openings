#!/usr/bin/env python3
"""Print opening stats and open an HTML board view."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from catan_openings.board import collect_node_stats, random_valid_board
from catan_openings.console import (
    print_board_ascii,
    print_catanatron_nodes_full,
    print_node_analysis,
    print_seat1_recommendation,
)
from catan_openings.opening import recommend_seat1_first

from catan_openings.html_board import write_and_open


class _Tee:
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data: str) -> None:
        for stream in self._streams:
            stream.write(data)

    def flush(self) -> None:
        for stream in self._streams:
            stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze Catan opening vertices with catanatron (pip scores + HTML board)."
    )
    parser.add_argument(
        "-o",
        "--html",
        type=Path,
        default=Path("catan_board.html"),
        help="HTML output path (default: catan_board.html)",
    )
    parser.add_argument(
        "--no-open",
        action="store_true",
        help="Write HTML but do not open a browser",
    )
    parser.add_argument(
        "--allow-adjacent-68",
        action="store_true",
        help="Accept boards where 6 and 8 share an edge",
    )
    parser.add_argument(
        "--log",
        nargs="?",
        const=Path("catan_last_run.log"),
        type=Path,
        help="Also save all terminal output to a file (default: catan_last_run.log)",
    )
    parser.add_argument(
        "--recommend",
        action="store_true",
        help="Recommend seat-1 first settlement + road (heuristic + light deny)",
    )
    parser.add_argument(
        "--seat",
        type=int,
        default=1,
        choices=[1],
        help="Draft seat (only seat 1 supported today)",
    )
    parser.add_argument(
        "--block-alpha",
        type=float,
        default=0.3,
        help="Weight for denying the next player's best remaining vertex (default: 0.3)",
    )
    args = parser.parse_args()

    log_file = None
    log_path = None
    old_stdout = sys.stdout
    if args.log is not None:
        log_path = args.log.resolve()
        log_file = log_path.open("w", encoding="utf-8")
        sys.stdout = _Tee(old_stdout, log_file)

    if args.allow_adjacent_68:
        from catanatron.models.board import Board

        board = Board()
    else:
        board = random_valid_board()

    m = board.map
    print_board_ascii(m)
    nodes = collect_node_stats(m)
    print_node_analysis(nodes)
    if args.recommend:
        if args.seat == 1:
            rec = recommend_seat1_first(board, block_alpha=args.block_alpha)
            print_seat1_recommendation(rec)
    print_catanatron_nodes_full(m)

    out = write_and_open(m, args.html, open_browser=not args.no_open)
    print(f"\n[+] Wrote {out}" + ("" if args.no_open else " and opened in browser."))
    if log_path is not None:
        print(f"[+] Log saved to {log_path}")

    if log_file is not None:
        sys.stdout = old_stdout
        log_file.close()


if __name__ == "__main__":
    main()