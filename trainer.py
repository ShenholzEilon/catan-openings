"""Interactive master placement trainer: guess each of the 8 opening picks, then see the master's choice explained."""

from __future__ import annotations

import argparse
import atexit
import os
import random
import time
import webbrowser

from catan_openings.calibrate import Calibrator
from catan_openings.planner import Planner
from catan_openings.simulate import Simulator, default_sim_workers, reap_orphan_pool_workers
from catan_openings.web import Trainer, serve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=90, help="simulated games per pick (more = stronger, slower)")
    parser.add_argument("--candidates", type=int, default=9, help="top corners by formula per pick (plus special ones)")
    parser.add_argument("--workers", type=int, default=None, help="sim process-pool size (default: capped, see CATAN_SIM_WORKERS)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=None, help="seed for the simulation dice")
    parser.add_argument("--no-open", action="store_true", help="do not open the browser")
    args = parser.parse_args()

    # Force-killed trainers / Cursor OOMs leave ProcessPool workers behind (each loads v89w).
    n = reap_orphan_pool_workers(aggressive=True)
    if n:
        print(f"Reaped {n} orphan sim worker(s) from earlier sessions")

    workers = args.workers if args.workers is not None else default_sim_workers()
    # One shared pool for master + user-corner catch-up + calibration (was 2 pools ≈ cpu_count workers).
    sim = Simulator(workers=workers)
    planner = Planner(sim, random.Random(args.seed), n_games=args.games, n_candidates=args.candidates)
    # Lazy-start planner: do not burn the sim pool until the trainer UI needs a board.
    # Otherwise calibration fights the background precompute and looks "stuck".
    calibrator = Calibrator(sim, n_games=60, n_candidates=args.candidates, planner=planner)
    server = serve(Trainer(planner, sim), args.port, calibrator=calibrator)

    def _cleanup() -> None:
        try:
            server.shutdown()
        except Exception:
            pass
        try:
            planner.stop()
        except Exception:
            pass
        try:
            sim.close()
        except Exception:
            pass
        reap_orphan_pool_workers(aggressive=True)

    atexit.register(_cleanup)

    url = f"http://127.0.0.1:{args.port}"
    print(f"Trainer running at {url}  (Ctrl+C to stop)")
    print(f"Human-line calibration: {url}/calibrate")
    print(f"Sim workers: {workers} (cap reduces OOM risk; override with --workers / CATAN_SIM_WORKERS)")
    if not args.no_open:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        _cleanup()


if __name__ == "__main__":
    main()
