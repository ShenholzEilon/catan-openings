# Catan openings (catanatron)

Small terminal-first tool for teaching **good initial settlement spots** in Settlers of Catan. It uses [catanatron](https://github.com/bcollazo/catanatron) to randomize a standard board, prints pip-based stats in the console, and opens an HTML hex map.

## Setup

```powershell
cd catan-openings
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The GitHub version of catanatron is required: it has the strong `ValueFunctionPlayer` bot, which the PyPI release does not.

## Master placement trainer (interactive)

```powershell
.\.venv\Scripts\python.exe trainer.py
```

Opens `http://127.0.0.1:8000` in your browser. It plays a 4-player setup in snake order (players 1-2-3-4-4-3-2-1). For each of the 8 picks:

1. You click the corner where that player should settle, then click their road, then press **Submit my pick**. You can also press **Just show me** to skip guessing.
2. The page reveals the master pick: a gold ring and gold road, with your guess as a white dashed outline and the win % above each tested corner. You get a verdict: exact, close (statistically tied with the master pick on the same dice), or weaker.
3. The explanation covers:
   - why this corner (production, scarcity, archetype, numbers, ports, room to grow after the setup, what is left before your next pick, strong corners it blocks), plus a "close call" note when other corners are statistically tied
   - why this road (toward a corner that should still be open once everyone has placed, and the stronger corner that road does not reach)
4. **Next pick** moves on. After pick 8 you see the final setup, then **New board**.

Hover any corner to see its hexes and dots. The score counts 2 points per exact settlement, 1 per close one, and 1 per exact road (the road is only graded when your settlement matches the master's).

How a pick is chosen: the shortlist is not just the highest-dot corners. It also includes:
- the best corner for each scarce resource (75% of the board average or less)
- the best port corner
- the corner that fills your gaps (for second picks)
- the bot's own top 3, ranked by catanatron's value function

Each candidate is played out to the end of the game with **v89w + human-ish trade**
(`V89PortBuildPlayer`: ports over 4:1, surplus→shortage domestic, embargo at 7+) in all four seats —
see [STRATEGIES.md](STRATEGIES.md). Same dice for every corner. Opponents’ setup replies are noisy
(2nd/3rd choice 30%). Shortlist → round 1 → finalists (+ strategy champions) → road from those
sims (opening road that won the most; bake-off skipped for now). After
bot setting changes, run `trust_bots.py` (offers/confirms + master-pick win rate). Use `--games 60`
while iterating (round 1 ≈20, round 2 ≈40); `--games 30` is faster but noisier.

Every revealed pick is appended to `trainer_history.jsonl` (board, every corner's hexes, placements, master pick, all tested corners, explanation, and what the simulation saw: per corner its score, winners, most common setups, the road the player built and where its first new settlement went, plus the setup projection), so results can be reviewed later. `_investigate.py` rebuilds a logged board and replays chosen setups (including forced opponent placements) to check why a pick won.

Strategy grading: every pick grades corners under opening strategies (ows, city, wheat_engine, army,
settlement, wood-brick, scarce, port) and forces each champion into the sim. See [STRATEGIES.md](STRATEGIES.md).

Options: `--games 90` (games per pick; lower is faster but noisier), `--candidates 9`, `--workers N` (sim process pool; default capped at 4 to avoid OOM — each worker loads v89w), `--port 8000`, `--seed N`, `--no-open`. Stop with Ctrl+C.

**RAM / OOM:** Sim workers are heavy. The trainer now uses one shared pool (default ≤4 workers), reaps orphan `multiprocessing.spawn` processes on start/stop, and shuts the pool down cleanly. If Cursor ever force-kills a session, restarting the trainer clears leftovers; you can also set `CATAN_SIM_WORKERS=2` for a smaller footprint.

Limits: trade volume is closer to human tables now, but it is still bot-vs-bot — not proven
human-master. Research UI uses strategy champions (HIT/MISS), not old explain bullets.

## Board analysis

From `C:\Users\eilon\cursor-projects\catan-openings`:

```powershell
python show_board.py
```

Options:

- `--no-open` — only write `catan_board.html`
- `-o path\to\board.html` — custom HTML path
- `--log` — save all terminal output to `catan_last_run.log` (same folder)
- `--allow-adjacent-68` — skip the “no touching 6 and 8” filter
- `--recommend` — seat-1 first settlement + road (weighted production, pair plan, light deny)
- `--block-alpha 0.3` — how much to penalize leaving a strong spot for player 2

## What the terminal shows

1. **ASCII board** — resources and numbers in classic layout  
2. **Port map** — which node IDs touch each harbour  
3. **All nodes** — pip score (sum of dice probabilities on adjacent numbers)  
4. **Top nodes** — best vertices for first placements (ports highlighted)  
5. **Full catanatron dump** — nodes 0–53 with `adjacent_tiles`, `node_production`, ports (use `--log` to keep a file)

Pip score is a simple opening heuristic: higher means more expected production per roll. Later steps can add diversity (brick/ore), road reach, and second-settlement synergy.

## Human-line calibration (World Cup boards)

With the trainer running, open `http://127.0.0.1:8000/calibrate`. Archive a **master human game** (for later bot calibration):

1. Board (tiles + ports on any coastal spots) and seat order  
2. Opening snake: each of the 8 picks = settlement **and** road  
3. Final board progress (extra roads / settles / cities)  
4. Endgame per seat: knights, LA, LR, VP cards, total VP, and development cards still in hand (or check **unknown**)  

Use **Save master board** — writes `master_boards.jsonl` and can be **Load**ed back anytime. Optionally run selected-pick sims (with checkpoints / resume) from the calibrate UI, or headless via `calibrate_cli.py`.

**GitHub Actions (recommended for unattended runs):** push to GitHub, then Actions → **Calibrate** — see `actions_calibrate.md` (same picks 1+8 / 100/400 / checkpoint 500; resume via artifact).

**Free Colab (optional):** export the board, upload repo + JSON to Drive — see `colab_calibrate.md`.

## Project layout

| Path | Role |
|------|------|
| `trainer.py` | Interactive master placement trainer (web page) |
| `catan_openings/web.py` | Local HTTP server + trainer session |
| `catan_openings/static/trainer.html` | Interactive board page |
| `catan_openings/static/calibrate.html` | Human-line / World Cup calibration page |
| `catan_openings/calibrate.py` | Calibration runner (8 picks, force human node) |
| `catan_openings/human_board.py` | Rebuild map + seat order from entered tiles/ports |
| `catan_openings/planner.py` | Background computation of all 8 master picks |
| `catan_openings/lookahead.py` | Bots finish the setup to see which corners survive; road choice |
| `catan_openings/explain.py` | Master-level explanations (why this corner, why this road) |
| `show_board.py` | Board analysis CLI |
| `catan_openings/board.py` | Valid board generation + scoring |
| `catan_openings/opening.py` | Heuristic corner scoring (used to shortlist candidates) |
| `catan_openings/simulate.py` | Parallel playouts (`V89PortBuildPlayer` / v89w + human-ish trade) |
| `catan_openings/v89.py` | settlers_of_catan_rl v89w wrapper + port/domestic + spent_offers patch |
| `third_party/settlers_of_catan_rl/` | Upstream engine + `v89w.bin` weights |
| `catan_openings/master.py` | Per-pick recommendation (successive halving) |
| `catan_openings/strategies.py` | Strategy grades per corner (weights in `strategy_weights.json`) |
| `strategy_review.py` | Strategy grades vs simulation for a logged pick |
| `bot_audit.py` | How the simulation bots play (trades, robber, dev cards, discards) |
| `STRATEGIES.md` | Strategy method, features, findings, change log |
| `catan_openings/console.py` | Terminal output |
| `catan_openings/html_board.py` | SVG/HTML renderer + settlement/road overlay |