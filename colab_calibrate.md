# Free Colab calibration (picks 1 + 8)

Run human-line sims on Google Colab so your PC can sleep. Output is the same `jsonl` format as local (`master_boards.jsonl` checkpoints + final).

## What this run is

| Setting | Value |
|--------|--------|
| Board | your saved **World cup 2025** export |
| Picks | **1 and 8** |
| Round 1 | **100** games / shortlist corner |
| Round 2 | **400** extra / top 4 (+ human) |
| Checkpoint | every **500** playouts (resumable) |
| Workers | **2** (free Colab CPU is small) |

Expect this to take a long time on free Colab (often many hours; session may die — use `--resume`).

## One-time on your PC

```powershell
cd c:\Users\eilon\cursor-projects\catan-openings
.\.venv\Scripts\python.exe calibrate_cli.py --case-id "World cup 2025" --export-board exports\world_cup_2025_board.json
```

Upload to Google Drive, e.g.:

`MyDrive/catan/world_cup_2025_board.json`  
and also upload/zip this whole repo (or clone from git if you have a remote).

## Colab notebook cells

### 1) Mount Drive

```python
from google.colab import drive
drive.mount("/content/drive")
```

### 2) Get the code

```python
# Option A: upload a zip of catan-openings to Drive, then:
!unzip -q -o /content/drive/MyDrive/catan/catan-openings.zip -d /content/
%cd /content/catan-openings

# Option B: if the project is on GitHub:
# !git clone https://github.com/YOU/catan-openings.git
# %cd catan-openings
```

### 3) Install Python deps + build Rust `catan_engine`

The Windows `.pyd` in a zip **does not work** on Colab (Linux). You must compile `catan_engine` here or you get `ValueNet` missing.

```python
# Rust toolchain (once per runtime)
!curl https://sh.rustup.rs -sSf | sh -s -- -y
import os
os.environ["PATH"] = f"{os.environ['HOME']}/.cargo/bin:" + os.environ["PATH"]
# Don't use the Windows .venv from the zip
os.environ.pop("VIRTUAL_ENV", None)

!pip -q install "catanatron @ git+https://github.com/bcollazo/catanatron.git" numpy maturin

# Remove broken Windows venv so maturin won't target it
!rm -rf /content/catan-openings/.venv

# Build the engine into Colab's Python (takes a few minutes)
%cd /content/catan-openings/third_party/settlers_of_catan_rl
!maturin build --release -m catan_engine/Cargo.toml
import glob, subprocess, sys
wheels = sorted(glob.glob("catan_engine/target/wheels/catan_engine-*.whl"))
assert wheels, "no wheel built"
subprocess.check_call([sys.executable, "-m", "pip", "install", "--force-reinstall", wheels[-1]])
%cd /content/catan-openings

# Sanity check
import catan_engine
assert hasattr(catan_engine, "ValueNet"), catan_engine
print("catan_engine OK", catan_engine.ValueNet)
```

Also confirm weights exist:

```python
from pathlib import Path
w = Path("third_party/settlers_of_catan_rl/web/public/models/v89w.bin")
print("weights", w.exists(), w.stat().st_size if w.exists() else None)
```

### 4) Copy board JSON into the repo

```python
!mkdir -p exports
!cp /content/drive/MyDrive/catan/world_cup_2025_board.json exports/world_cup_2025_board.json
```

### 5) Run picks 1 + 8

```python
!python calibrate_cli.py \
  --board-json exports/world_cup_2025_board.json \
  --sim-picks 1,8 \
  --round1 100 --round2 400 \
  --checkpoint-every 500 \
  --workers 2 \
  --out /content/drive/MyDrive/catan/calibrate_out.jsonl \
  --note "colab picks 1+8"
```

### 6) If the session dies — resume

```python
!python calibrate_cli.py \
  --case-id "World cup 2025" \
  --history /content/drive/MyDrive/catan/calibrate_out.jsonl \
  --resume \
  --sim-picks 1,8 \
  --round1 100 --round2 400 \
  --checkpoint-every 500 \
  --workers 2 \
  --out /content/drive/MyDrive/catan/calibrate_out.jsonl
```

When finished, download `calibrate_out.jsonl` and append/merge into your local `master_boards.jsonl` (or Load the final line in the calibrate UI).

## Output you’ll get

Each checkpoint / final line includes:

- board + opening + progress/endgame  
- `sim_picks: [1, 8]`  
- `picks: [...]` with human rank/score/win and candidate tables  
- `resume_state` on partial lines (for `--resume`)  

That’s enough for later analysis.
