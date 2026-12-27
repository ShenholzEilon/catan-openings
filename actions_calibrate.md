# GitHub Actions calibration (picks 1 + 8)

Same headless run as Colab (`calibrate_cli.py`), but the job keeps going without a browser tab. Checkpoints land in the **calibrate-out** artifact (`calibrate_out.jsonl`).

## Regression boards and picks

The list of previously tested boards and picks is in `.cursor/rules/sim-profile-report.mdc`,
under **GitHub regression boards and picks**.

## Defaults

| Setting | Value |
|--------|--------|
| Board | `exports/world_cup_2025_board.json` |
| Picks | **1 and 8** |
| Round 1 | **100** / shortlist corner |
| Round 2 | **400** extra / top 4 (+ human) |
| Checkpoint | every **500** playouts |
| Workers | **4** (ubuntu-latest ~4 vCPU) |
| Job timeout | **350** minutes (hosted max is 6h) |

If the job times out or fails mid-run, re-run with **resume = true** (downloads the latest artifact and continues).

## One-time setup

1. Push this repo to **GitHub** (Actions only runs on github.com).
2. Confirm `exports/world_cup_2025_board.json` is on the default branch (re-export locally if the board changed):

```powershell
.\.venv\Scripts\python.exe calibrate_cli.py --case-id "World cup 2025" --export-board exports\world_cup_2025_board.json
```

3. Repo → **Actions** → **Calibrate** → **Run workflow**.

## Resume

Actions → Calibrate → Run workflow → set **resume** to `true` (leave other inputs as before).

## After it finishes

Download the **calibrate-out** artifact, then either:

- append/merge `calibrate_out.jsonl` into local `master_boards.jsonl`, or  
- open the calibrate UI and **Load** the final (non-partial) line.

## Limits

- Free **private** repos have a small monthly Actions minutes budget; **public** repos are looser.
- One job ≤ 6 hours. Long 100/400 runs may need a resume pass.
- No GPU needed; do not pick a GPU runner.
