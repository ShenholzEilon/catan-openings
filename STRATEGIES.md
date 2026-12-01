# Opening strategies: grading, testing, learning

This file is the shared notebook for the strategy work. Read it before changing anything in
`catan_openings/strategies.py`, `catan_openings/strategy_weights.json`, `strategy_review.py` or
`bot_audit.py`. Update the change log at the bottom whenever a definition, feature or weight changes.

## Why

The simulation already finds the pick that wins most often. What it does not give is the *plan*
behind it. A master looks at the board, asks which opening plan this board offers (cities and
development cards, roads and expansion, a monopoly on the scarce resource, a port engine...), and
takes the best corner for that plan. The strategy layer copies that:

1. Grade every legal corner under every strategy, using only what is visible at the moment of the pick.
2. Each strategy's best corner (its **champion**) is put into the simulation and plays the full game
   count, so strategies are compared on the same dice.
3. The simulation decides which strategy wins on this board (HIT = a champion equals the master).
4. **Cross-strategy grades:** the highest champion grade across strategies should be the master's
   corner (or very close in sim). If a weaker plan grades 87 while the master grades 64, calibrate.
5. After each board we compare grades with the results and adjust weights, definitions, or add a
   strategy. When the master's corner is no strategy's champion, that is a **miss** and it means a
   strategy is missing or mis-weighted.

## Agreements (every future run)

- **Approval first:** do not change weights, features, eligibility, or add/remove a strategy unless
  the user explicitly approves that change.
- **Keep history:** do not wipe `trainer_history.jsonl` when moving to the next board — it feeds
  `--regress`. Log only **compact** finish stats (cities / settlements / road / army / VP cards),
  not full game replays.
- **Review from logged sims:** use the trainer’s stored results for conclusions. Do not lean on
  tiny re-runs as the evidence (optional sketches for “how a game looked” only).
- **Weak master (< ~30% win):** when every corner (including the master) is under ~30% win, the
  board is a toss-up. Do **not** treat the master’s node as strong evidence for eligibility or
  weight changes — note it, but do not “fix toward master.”
- **Only clear gaps:** if a strategy’s champ sims close to the master (within noise — e.g. a few
  win-% points / ~0.04 score), leave it alone. Fix only when grade order or eligibility is clearly
  wrong vs a decisive sim gap.
- **`port` = 2:1 engines only:** a 3:1 on a fat wheat/ore corner is usually a production/city plan
  with gravy, not a port plan. `port` is matching **2:1** only; leave 3:1 corners to city / ows /
  wheat_engine.

## How we work (one board at a time)

1. Start the trainer (`.\.venv\Scripts\python.exe trainer.py`), play the first pick, reveal it.
   The pick is logged to `trainer_history.jsonl` with the full strategy report. **Master** = the
   simulation winner (our pick oracle). Strategies explain it; they do not choose it.
2. Run `.\.venv\Scripts\python.exe strategy_review.py`. It prints, for the last logged pick:
   - each strategy's champion with grade, features and simulation result, ranked by the simulation
   - where the master's corner stands in every strategy, and **MISS** if it is no champion
   - inside each strategy: whether the grade order matches the simulation order (pairs in the same order)
   - **adjust toward master**: feature gaps vs each strategy's champion (what to nudge in weights)
3. Optionally run `.\.venv\Scripts\python.exe bot_audit.py` / `trust_bots.py` (pick-1) to check how
   the bots played.
4. Discuss with the user, then change weights/definitions **only after approval**. Log the change
   below.
5. **Before the next board**, run `.\.venv\Scripts\python.exe strategy_review.py --regress`.
   It re-grades every graded pick-1 in history with the *current* `strategy_weights.json` against
   the *stored* simulations (no new games). Exit code 1 on HIT→MISS or a champion move to a
   worse-sim corner. `strategy_review.py --all` only tallies the grades as they were logged.

Rules carried over from the explanation work: a reason (and a feature) must be visible on the board
at the moment of the pick. Finished games are used to check and tune, never as a feature. Do not use
one bot playout to claim a corner stays open; we only *assume* a corner is available.

## Shared terms

- **Dots**: `6 - |7 - number|` per hex, summed over a corner's hexes. Real production of a resource
  is 3 or more dots of it.
- **Placements before next**: settlements the other seats place before this seat's next one. Pick k
  in 1..4: `8 - 2k` (seat 1 pick 1: 6). Picks 5..8: the picks still left in the setup.
- **Demand set**: after removing the corner and its neighbors, the corners at or above the dot line of
  the richest `placements before next` corners. These are what the seats before you take.
- **Assumed available**: a corner two roads down this road, still legal, not in the demand set and
  not next to a demand corner. A **good** available corner has 7+ dots.
- **Lowest resource**: the resource(s) with the smallest board supply. **Scarce**: 75% of the board
  average or less (same rule as the explanations).
- **Combined production**: this corner plus the seat's settlements already placed (matters for
  second picks).
- **Assumed second (`best_second`)**: richest *good* corner two roads down this road that is
  still assumed available (demand filter). Board-visible only.
- **Shared second-pick features** (wired into ows, army, settlement, wood_brick):
  - `pair_complete`: how many *new* real resources the assumed second adds, `/3`, capped
    (0 if no good second).
  - `number_spread`: how many new numbers (not 2/12) the second adds vs this corner, `/3`, capped
    (0 if no good second).
  - `road_port`: 1 if the good second is a port; **0.5** if any available spot down the road is
    (even thin ports when no good second).
  - `road_scarce`: 1 if the good second has real scarce production; **0.5** if some available does.

## Strategies and features

Every feature is between 0 and 1. Grade = `100 * sum(weight * feature) / sum(weight)`. Weights are
in `catan_openings/strategy_weights.json` (edit there, no code change needed). Each strategy grades
every road from the corner and keeps the best one. A corner that does not meet a strategy's
eligibility rule gets no grade in it.

### Shared second-pick / board models
- **Seat timing / snake demand** (`placements_before_next` → `demand` → `is_available`): before
  your next settle, simulate that many opponent placements in cascade — each takes the richest
  still-free corner, then that node + neighbors leave the pool. Used by setup #2 and road #2.
- **Road #2** (`good_available` / `best_second`): good corner two roads down the first road.
- **Setup #2** (`setup_available` / `best_setup_second`): good corner **anywhere** assumed free
  after the snake. Used for `setup_complete` and `path_or_setup`.
- **`block_strong`**: deny/block — share of strong legal corners (by dots) removed by this settle
  (the node + neighbors). Soft on ows / city / army / settlement / wood_brick.

### `ows`: ore-wheat-sheep (cities and development cards)
Eligible: real **ore**, plus real wheat or sheep (wheat+sheep with no ore is not ows).
- `ore`: combined ore `/8`, capped; **×0.55** when wheat is missing (dual-ore+sheep without food
  must not outrank ore+wheat(+wood)).
- `wheat`: held `/5`, or **0.55 × `path_or_setup`** when missing (soft food via road/#2).
- `sheep`: held `/5`, or **0.55 × `path_or_setup`** when a sheep path exists (omit if none —
  same dilute-by-absence as before when there is no wool plan).
- `city_pair`: 1 when both wheat+sheep held; or ore+wheat with sheep `path_or_setup` / dual ore /
  ore ≥ 8; or **ore+sheep with wheat `path_or_setup`** / dual ore / ore ≥ 8 (symmetric third
  resource — sheep-first is a real city/dev plan, not only wheat-first); else **0.35**. Dual ore
  banking only on a full wheat setup cover stays **0.75**.
- `wood`: only when really held (`/5`) — road helper; scrap wood alone is not the plan.
- `road_covers_missing`: average over missing ows resources of whether **this opening road**
  expands into them — **1** if the far vertex produces it (direction into that hex) or a good
  assumed-free corner two roads down has it; **0.5** if only a thin assumed-free spot does;
  **0** if only setup #2 elsewhere covers it. Demand-filters settle targets; far-end production
  still counts when the far vertex is adjacent/contested (you are building toward the hex).
- `holds_lowest`: lock board-lowest resource(s); **1.0** when two+ lowests are held (spot-pick
  vs a thinner ore+wheat wing that leaves a contested lowest free).
- `followup`: average of `path_or_setup` for each missing ows resource.
- `setup_complete`: fraction of missing ows resources covered by best setup #2.
- `dots` + road second-pick features.

### `city`: heavy ore (city upgrades without full ows)
Eligible: ore ≥ 5 dots and real brick or wheat (e.g. double ore + brick). Full ows still belongs
to `ows`; this covers the ore+brick city opener a far 3:1 used to steal.
- `ore`: `/8`, capped.
- `dual`: **0.95** if two ore hexes **and** real wheat; **0.85** if dual ore only; else 0.4.
- `brick`: only when really held.
- `wheat`: always scored (`/5`, 0 if brick-only) so brick-path cities dilute slightly.
- `sheep` / `sheep_followup`: corner, road, or setup #2.
- `setup_complete` for sheep/brick/wood + road second-pick features + `dots`.

### `wheat_engine`: heavy wheat (cities / development cards without full ows)
Eligible: combined wheat ≥ 5 dots **and** either (a) city follow-up for ore/sheep averaging ≥ 0.5
via `path_or_setup`, or (b) dual wheat + real wood (wood-backed engine — city path soft).
Bare dual-wheat with no wood still needs city follow-up ≥ 0.75.
- `wheat`: combined wheat `/8`, capped.
- `dual`: 1 if two wheat hexes, else 0.4; **0.55** if dual but no wood (soft).
- `wood`: always scored `/5` (0 if absent) — city-food helper.
- `wood_tempo`: road/settlement tempo — **1** if real wood + brick on corner or assumed #2,
  **0.85** if real wood alone, else **0** (sims: dual-wheat+wood wins on LR / board presence).
- `city_followup`: average of ore/sheep `path_or_setup` (held, road #2, or setup #2). Soft **0.35**
  when eligibility is wood-backed and the city path is still thin.
- `dots`.

### `army`: heavy sheep (knights / largest army / development cards)
Eligible: real wheat, plus either sheep ≥ 5 (classic dual/heavy sheep) **or** a soft seed —
real sheep (≥3) with wood tempo and/or ore `path_or_setup`, and a stronger sheep corner
(≥5) still assumed free on road or setup #2.
- `sheep`: `/8`, capped.
- `dual`: 1 if two sheep hexes, else 0.4; **0.55** if dual but ore follow-up < 0.5; soft seeds
  cap dual at **0.4**.
- `wheat`: `/5`, capped (food for the army plan).
- `ore_followup`: always scored (0 if missing) so no-ore army plans dilute.
- `dots` + shared second-pick features.

### `settlement`: brick + wheat (build more settlements)
Eligible: real brick and real wheat. Dual-wheat + brick with no sheep/wood is left to
`wheat_engine` (not this plan).
- `brick`: `/5`, capped.
- `wheat`: `/8`, capped.
- `strong_wheat`: 1 if wheat ≥ 5 dots, else 0.4 (soft weight — do not outshout ows).
- `parts`: how many of wood/brick/sheep/wheat are really held, `/4`.
- `builder`: 1 if real sheep/wood on corner; **0.85** if wood/sheep on assumed road/setup #2;
  **0.7** if ≥2 dots of either on corner; **0.45** scrap; **0.25** if neither.
- `wood`: always scored (`/5`).
- `sheep`: scored when real, or when wood is missing (wood alone is enough as the builder third —
  do not zero-punish missing sheep on a wood+brick+wheat opener).
- `trinity`: 1 when wood+brick+wheat are all real on the corner (build-ready pick 1).
- `holds_lowest`: board-lowest held — **1.0** if two+ lowests or wood; else 0.85; scrap ≥2 → 0.5.
- `build_kit`: fraction of the four settlement resources covered by corner + assumed #2 (`/4`).
- `wheat_flood`: 1 when wheat supply ≥ 1.3× average (0.6 at ≥ 1.15×) — expansion beats another
  wheat engine on a wheat-heavy board.
- `dots` + shared second-pick features.

### `wood_brick`: roads and expansion
Eligible: real wood and brick (combined), or one of them here and the other on a good available
corner down the road (that half counts at **25%**). Also needs food/wool: real wheat+sheep
combined on the corner (≥3), **or** wheat/sheep via road/setup #2 (soft — same idea as
settlement builder-via-#2). Bare wood+brick with no food plan is out.
- `wood`, `brick`: dots `/5`, capped.
- `on_corner`: 1 if both wood and brick are on the corner, else 0.2.
- `room`: good available corners down the road, capped at 2, `/2`.
- `wheat_sheep`: combined wheat + sheep `/5` (heavy — the plan must build); **×0.85** when
  food is only via #2.
- `trinity`, `holds_lowest`, `build_kit`, `wheat_flood`: same meanings as `settlement`.
- `dots` + shared second-pick features.

### `scarce`: scarce resource (hold it and block it)
Eligible: real production of a **scarce** resource on the corner (≤75% of board-average supply).
Merely being the lowest resource is not enough.
- `share`, `severity`, `denial`, `dots`.
- `second_plan`: wheat/ore on the corner or soft on setup #2 — scarce-only road fuel
  without a city/dev follow-up must not shout.
- `few_strong`: high when few ≥7-dot corners remain after this settle (`1 - left/8`). Many
  strong leftovers (typical seat 1) → low — scarce is usually not pick 1 unless share/dots/
  second_plan already carry.

### `port`: matching **2:1** port engine only
Eligible: a 2:1 port on the corner, or two roads down the road, with **6+** matching dots
(corner combined, or the port corner's production of that resource). **3:1 is not eligible** —
those corners belong to city / ows / wheat_engine. Distant production+path is a real opener.
- `match`: matching dots `/8`, capped.
- `port_type`: always 1 (2:1 only; kept for weight schema).
- `helper`: non-port production `/6` — pure dumps (only the port resource) dilute hard.
- `near`: on-corner **1**, or **0.45** if helper thin; distant **0.55** if helper ≥ 0.5 else **0.4**.
- `city_match`: ore/wheat/sheep match `/8` (×0.7 distant; ×0.55 on-corner thin helper);
  **0.25** for wood/brick 2:1.
- `dots` (soft).

### Ideas not built yet
- A **road to the lowest resource** plan: take strong non-lowest production now, aim the road at an
  available corner with the lowest resource. (Suggested by the 2026-11-20 01:21 board, see below.)
- Wire shared second-pick features into `wheat_engine` / `port` / `scarce` if MISSes need them.
- Richer pair plans (explicit “complete ows on #2”).
- Snake demand that picks by strategy (not only max dots).

## What gets logged

`trainer_history.jsonl` → `analysis.strategies` per pick:
`supply`, `lowest`, `scarce`, `placements_before_next`, and per strategy `label`, `champion`
(`node`, `road`, `grade`, `features`, `note`), `eligible` (how many corners), `top` (6 best), and
`grades` (every eligible corner). `master_fit` gives the master corner's grade and rank in every
strategy. Simulation results per corner are in `analysis.corners` (games, score, winners by color,
plus compact `finish`: avg cities/settlements, longest-road rate, army rate, avg VP cards).

Cost: champions not already among the finalists play the full game count, so a pick can take a bit
longer than before.

## Can we trust the bots?

**Nothing open-source is proven master / top-human.** Every public number is bot-vs-bot. For
opening research we still need the strongest *trading* 4-player bot we can run in batch.

### Ranking (as of 2026-11-21)

| Rank | Project | Evidence | Trades | Fit for us |
|------|---------|----------|--------|------------|
| 1 | [TSVRN9/settlers_of_catan_rl](https://github.com/TSVRN9/settlers_of_catan_rl) (`v89w`) | **85%** of 2,000 vs 3× JSettlers 2.6.10; **93.9%** of 1,000 vs 3× Catanatron AlphaBeta. Searches trade offers (haggles). | Yes | **Live playout bot** |
| 2 | [mcrco/catanrl](https://github.com/mcrco/catanrl) | ~90% vs ValueFunction in **2-player** | Unclear for 4p | Wrong player count for our trainer. |
| 3 | [AlphaSettler](https://github.com/seanpatrickmay/AlphaSettler) | ~58.5% seat share vs 3× Catanatron AB; no JSettlers arena yet | Optional | Fast Rust engine; weaker published bot results than #1; nets not in repo. |
| 4 | Catanatron AlphaBeta | Stock leaderboard | No P2P | Too weak for scarce/port research. |
| — | Our `HumanishPlayer` | Temporary VF + crude 1:1 trades | Weak yes | Retired for playouts. |

JSettlers robots are the old academic baseline (not masters). Beating them 85% is the strongest
*published* open result in 4-player with real trading. It is still not “plays like a human master.”

### Current player — LIVE (2026-11-24)
`V89PortBuildPlayer` (`catan_openings/v89.py`) = settlers_of_catan_rl **v89w** with trade search
**`vnets3w40c2x`** (depth 2, k=3, shortlist 40, **stop after 2 refusals**/turn — their site bot),
plus human-ish ports (prefer 2:1/3:1 over 4:1; force port when it unlocks a build / dumps >7) and
domestic (accept surplus→shortage; ≤1 completed deal/turn; embargo at 7+ VP). Plain `V89Player`
is the same net without that wrapper. Not `a99` haggling (pathological in 4×v89w self-play).
Weights: `third_party/settlers_of_catan_rl/web/public/models/v89w.bin`. Engine: Rust
`catan_engine` in the venv. Stock catanatron `Game` loop + `spent_offers` patch.

**2026-12-01 bot phases (generic):** (1) calibration scores human settle+**recorded road** via
`force_roads`; (2) affordable **city** always taken; (3) **expand-first** — while a resource is
missing, only settle/road toward nodes that **add that resource** (hold once the tip is on our
roads); (4) **port-city engine** after expand when all five resources + ore/wheat + a 2:1 port:
hold roads until 1st city; force shortfall ports at hand ≥4; no DEV until 1st city unless
already in-hand at hand ≤7 and shortfall >2; chase one-card-short ore/wheat via port/bank
or synth 1:1 offer (don't end); overweight dumps never spend needed ore/wheat; until 2nd
city prefer city/devs over sprawl (`city_fuel_audit.py`). Local pick-8 after
these chase rules: 1st city ~11.1 our rounds, ~60% WR / 40 games.

Expect ~15–40+ min per pick at `--games 90`; use `--games 30` while iterating. Re-check trust with
`trust_bots.py` after bot setting changes (offers/confirms/discards + master-pick win rate).

Build deps (one-time): Rust stable, VS 2022 Build Tools (C++), then from a VS Developer shell:
`maturin develop --release -m third_party/settlers_of_catan_rl/catan_engine/Cargo.toml`.

### Old audit (ValueFunction, before Humanish)
Audit on 2026-11-21 board 1 pick 1 (60 games): winners by cities (~3.2) + often longest road.
~17 discarded cards/player/game. Robber hits leader ~65%. **Zero** player trades.

## Findings per board

### 2026-11-21 00:31, board 1 pick 1 (first graded pick)
Master node 1 (WOOD 11, BRICK 10, ORE 9; 9 dots), road 1-2. Supply brick 6 / ore 7 scarce.
Scarce champion = master (grade 82, rank 1 of 8). Win 42%. Other champions: ows 23 (20%),
port 18 (21%), production 16 (11%), wood_brick 4 (7%). When Orange leaves brick (node 4), White
takes node 1 in the usual setup and wins ~half the games. HIT for scarce. Production grade order
disagrees with sim (node 1 ranked 14th by grade, 1st by sim) — expected: production ignores scarce.
Port grades look noisy vs sim. wood_brick only 0/1 ordered pairs (too few). No weight change yet.

### 2026-11-20 01:21, board 1 pick 1 (graded afterwards, before this layer existed)
Master node 9 (brick 9, wheat 3, ore 10; 9 dots), road 8-9 toward the board's only sheep (nodes 7
and 27). Ore and sheep are the lowest (9 dots each), nothing scarce. Re-graded: node 9 is no
strategy's champion (scarce rank 9 of 16, port 5 of 35, production 10 of 54). Champions: ows node 18,
wood_brick node 4, scarce node 8, port node 21, production node 18. In that board's games node 9
won 47% vs node 18 43% (close), node 8 33%, node 4 13% (30 games). A MISS: the plan "lowest resource
down the road" is not covered.

## Change log

- 2026-11-20: first version. Five strategies, weights as in `strategy_weights.json`. Champions added
  to the shortlist and always played to the full game count. `strategy_review.py`, `bot_audit.py`.
- 2026-11-21: research mode — page shows strategy champions (HIT/MISS); explain why/road no longer
  computed. Temporary `HumanishPlayer`. Target playout bot: settlers_of_catan_rl v89w (needs Rust).
- 2026-11-21: stopped computing explain bullets in `build_result` (empty why/road_why).
- 2026-11-21: `simulate.PLAYER_CLS = V89Player` (v89w + trade search). Humanish retired for playouts.
- 2026-11-21: road bake-off uses round-2 seed count (not full `n_games`). `strategy_review.py --regress`
  re-grades history after weight changes. Page shows strategy feature breakdown.
- 2026-11-21: playout trade search switched **a99 → c2** (`vnets3w40c2x`). `trust_bots.py` checklist:
  on last board, c2 offers ~116/game (a99 ~1400), master win 38% vs logged 40% (0/6 was noise).
- 2026-11-21: cleared `trainer_history.jsonl` (pre-c2 / unreviwed). Fix: road bake-off no longer
  overwrites the master's settlement stats (UI showed 30%/20g vs rival 40%/30g unfairly).
- 2026-11-21: added `wheat_engine` (wheat≥5). Production `denial` weight 0.15→0.05 (more to dots/numbers).
  Port / wood_brick unchanged. Compact `finish` path logged per simulated corner.
- 2026-11-21: **removed `production`**. `scarce` = true scarce only. `ows` sheep only if held; softer
  followup. `wheat_engine` needs wood or city follow-up. `wood_brick` `on_corner` + weaker road half.
  `port` `city_match` (prefer ore/wheat/sheep ports over wood/brick).
- 2026-11-21: **cross-strategy grades** — top champion grade should be the master (or close).
  `ows` requires ore + wheat/sheep; scores held resources only; `city_pair` when ore+wheat;
  ore `/8`. `wheat_engine` requires city follow-up ≥0.5. `wood_brick` road-half 25% /
  `on_corner` 0.2. `port` softens distant 3:1; 2:1 needs 6+ match dots.
- 2026-11-22: added **`settlement`** (brick+wheat; dual-wheat-only left to wheat_engine).
  `port` softens distant 2:1 (`near` 0.4, city_match ×0.7). `wheat_engine` left unchanged.
- 2026-11-22: `ows` soft `city_pair` without sheep path; optional `wood` helper. `port` softens
  thin on-corner 3:1. `wheat_engine` still unchanged.
- 2026-11-23: `settlement` adds `builder` + soft wood; quieter vs ows. `port` 3:1 also needs 6+ match.
- 2026-11-23: added **`army`** (sheep≥5 + wheat). `wood_brick` requires food/wool. `port` boosts
  strong distant 3:1 on fat corners (sim was ahead of grade).
- 2026-11-23: shared **`best_second`** + `pair_complete` / `number_spread` / `road_port` /
  `road_scarce` on ows, army, settlement, wood_brick (assumed available only).
- 2026-11-23: added **`city`** (ore≥5 + brick/wheat). Reverted strong distant-3:1 port boost —
  those spots are city plans, not port plans.
- 2026-11-23: review guidelines — weak master (<~30% win) ⇒ no strong conclusions; only fix clear
  sim gaps (ows-close cases leave alone).
- 2026-11-23: **`port` = 2:1 only** (drop 3:1). Soften `wheat_engine` (always score wood; dual
  soft without wood; wood weight up) and `army` (always score ore_followup; dual soft without ore
  path; ore_followup weight up).
- 2026-11-23: `wheat_engine` `city_followup` credits **held** real ore/sheep (not only road
  follow-up) so dual wheat + ore on the corner is eligible.
- 2026-11-23: `ows` softs ore without wheat + always scores wheat (0 if missing) so dual-ore+sheep
  does not outrank ore+wheat(+wood). Lift `settlement` / `wood_brick`; soft `city` dual (0.85) +
  always score wheat (brick-only dilutes). Leave `wheat_engine` unchanged.
- 2026-11-23: `settlement` / `wood_brick` add `trinity` (wood+brick+wheat ready), `holds_lowest`,
  `build_kit` (4 settlement resources after #2), `wheat_flood` (prefer expansion when wheat is
  abundant).
- 2026-11-23: **setup-style #2** (`best_setup_second` / `setup_complete` / `path_or_setup`) for
  ows, city, army, settlement, wood_brick. `ows` dual-ore+wheat gets full `city_pair`; followup
  uses setup coverage (e.g. sheep on free #2). `city` dual+wheat dual 0.95. `port` adds `helper`,
  quiets on-corner pure dumps, lifts distant+production. `scarce` adds `second_plan` (wheat/ore
  only). Accepted regress noise: old board ows champ swap while HIT via settlement; old 3:1 port
  HIT→wheat_engine (intentional 2:1-only).
- 2026-11-23: shared **`block_strong`** (deny/block strong legal corners by settling here).
- 2026-11-23: **snake demand** — cascade re-rank (each opponent take removes node+neighbors, then
  next richest) instead of freezing today’s top-k dots line.
- 2026-11-23: `wheat_engine` **`wood_tempo`** (roads/settlements, not only city helper). `scarce`
  **`few_strong`** — dampen when many strong corners still open (opportunity cost / early-seat).
  Dropped “claim scarce on #2” as a scarce plan.
- 2026-11-24: `ows` **`holds_lowest`** (full credit when locking two+ board-lowests — spot-pick vs
  thinner ore+wheat wings). `settlement` **builder via assumed #2** wood/sheep; soft weight up on
  builder / holds_lowest. City left alone (already championed the hybrid expand+city master).
- 2026-11-24: `road_port` / `road_scarce` still soft-credit (0.5) from available down the road when
  there is no *good* assumed second (thin port hexes no longer wipe to 0).
- 2026-11-24: **`V89PortBuildPlayer`** is the trainer / simulate default — port-over-4:1; force
  2:1/3:1 for builds / overweight hands; accept surplus→shortage domestic offers (confirm stays
  with the net); ≤1 completed deal/turn; embargo at 7+. Audit ≈26 offers / ≈11.5 completed
  per player (human ~25–40 / ~8–12). Plain `V89Player` kept for A/B. Note: trust_bots
  `avg offers` is table-wide — divide by 4 for per-player.
- 2026-11-25: `wood_brick` allows **food via #2** when both wood+brick are on the corner and
  wheat/sheep are fully covered by road/setup #2; `wheat_sheep` ×0.85. Weights: raise `brick` /
  `dots`, soften on-corner food/`holds_lowest`/`build_kit`/`setup_complete` so fat brick+wood
  beats sheep-on-spot expanders that sim worse.
- 2026-11-26: `wheat_engine` city follow-up uses **`path_or_setup`** (road #2 or setup #2, not
  road-only); dual wheat + wood may enter with soft `city_followup` when ore/sheep path is still
  thin. `army` soft entry: real sheep+wheat with wood or ore path when a heavier sheep corner
  remains assumed free on #2.
- 2026-11-26: dropped road bake-off — master road is the opening road that **won the most** in
  that corner's settlement playouts (ties: win rate, then sample size).
- 2026-11-26: `ows` **`city_pair` symmetric** — ore+sheep with wheat via road/setup #2 gets the
  same full pair as ore+wheat with sheep via #2 (end boards: sheep-first wins often via LA/devs,
  not only cities).
- 2026-11-26: `ows` soft-credits **path wheat/sheep** (0.55 × `path_or_setup`) and raises `sheep`
  weight 0.08→0.12 so sheep-first ows are not drowned by held-wheat-only scoring.
- 2026-11-26: `ows` **soft scrap wood** (≥2 → 0.85 tempo flag) + weight nudge (`dots`/`wood` ↑,
  soft `pair_complete` / `number_spread` / `road_scarce` ↓) so production+tempo beats a
  dual-sheep coastal #2 story.
- 2026-11-27: replaced scrap-wood proxy with **`road_covers_missing`** — this opening road
  expands into the missing ows resource (far-end production or free 2-road targets); setup #2
  alone no longer ties sheep-first corners that point away from food.
