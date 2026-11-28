"""Compare strategy grades with the simulation for a logged pick; re-grade history for regressions.

Usage:
    .\\.venv\\Scripts\\python.exe strategy_review.py            # last logged pick + adjust hints
    .\\.venv\\Scripts\\python.exe strategy_review.py --line -3
    .\\.venv\\Scripts\\python.exe strategy_review.py --all      # tally HIT/MISS from stored grades
    .\\.venv\\Scripts\\python.exe strategy_review.py --regress  # re-grade every graded pick with
                                                               # current strategy_weights.json

`--regress` rebuilds each board, grades with today's weights, and checks against the *stored*
simulation (no new games). Use after every weight/feature change before trusting the next board.

See STRATEGIES.md.
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTHONHASHSEED", "0")

HISTORY = Path(__file__).parent / "trainer_history.jsonl"


def _entries():
    with HISTORY.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _entry(index: int) -> dict:
    lines = HISTORY.read_text(encoding="utf-8").splitlines()
    return json.loads(lines[index])


def _sim(analysis: dict, node: int) -> dict | None:
    s = analysis["corners"].get(str(node))
    if not s or not s["games"]:
        return None
    return {
        "games": s["games"],
        "win": s["winners"].get(analysis["color"], 0) / s["games"],
        "score": s["score"],
    }


def _fmt_sim(sim: dict | None) -> str:
    if sim is None:
        return "not simulated"
    return f"win {sim['win']:.0%}  score {sim['score']:.3f}  ({sim['games']} games)"


def _hits(rep: dict, master: int) -> list[str]:
    return [
        n
        for n, s in rep["strategies"].items()
        if s.get("champion") and s["champion"]["node"] == master
    ]


def _features_for(s: dict, node: int) -> dict | None:
    ch = s.get("champion")
    if ch and ch["node"] == node:
        return ch.get("features")
    for row in s.get("top") or []:
        if row["node"] == node:
            return row.get("features")
    return None


def _adjust_hints(rep: dict, analysis: dict, master: int) -> None:
    """What to change so a strategy's champion matches the sim master (or rises in rank)."""
    print("\n-- adjust toward master (features / eligibility) --")
    color = analysis.get("color")
    for name, s in rep["strategies"].items():
        ch = s.get("champion")
        fit = (rep.get("master_fit") or {}).get(name) or {}
        if ch and ch["node"] == master:
            print(f"  {name:11} already champion (grade {ch['grade']})")
            print(f"              features {json.dumps(ch.get('features') or {})}")
            continue
        if not fit.get("eligible"):
            print(f"  {name:11} master not eligible — change the eligibility rule, or accept MISS here")
            if ch:
                print(f"              current champ node {ch['node']} grade {ch['grade']}: {ch.get('note')}")
            continue
        ch_feats = (ch or {}).get("features") or {}
        m_feats = _features_for(s, master)
        sim_m = _sim(analysis, master)
        sim_ch = _sim(analysis, ch["node"]) if ch else None
        print(
            f"  {name:11} master grade {fit['grade']} rank {fit['rank']}/{fit['of']}"
            f"  | champ node {ch['node'] if ch else '?'} grade {ch['grade'] if ch else '?'}"
        )
        print(f"              master sim {_fmt_sim(sim_m)}  | champ sim {_fmt_sim(sim_ch)}")
        if m_feats is None:
            print("              (master features not in top-6 of the log — re-open the pick or use --regress)")
        else:
            keys = sorted(set(ch_feats) | set(m_feats))
            deltas = []
            for k in keys:
                a, b = float(m_feats.get(k, 0)), float(ch_feats.get(k, 0))
                if abs(a - b) >= 0.05:
                    deltas.append(f"{k} master={a:.2f} champ={b:.2f}")
            if deltas:
                print(f"              feature gaps: {'; '.join(deltas)}")
                print("              raise weights on features where master is higher, or lower where champ is inflated")
            else:
                print("              features close — champ likely wins on a tiny margin; nudge weights or notes")
        if color:
            pass  # color reserved for future seat-aware hints


def review(entry: dict) -> None:
    a = entry.get("analysis") or {}
    rep = a.get("strategies")
    r = entry["result"]
    print(f"{entry['time']}  board {entry['board']}  pick {entry['pick']}  playing {a.get('color')}")
    if not rep:
        print("This pick was logged before strategy grading existed.")
        return
    master = r["master"]["node"]
    # Prefer today's weights so adjust hints match what we would ship next.
    if entry["pick"] == 1 and not entry.get("buildings_before"):
        try:
            rep = _regrade(entry)
            print("(grades re-computed with current strategy_weights.json)")
        except Exception as exc:
            print(f"(using stored grades — re-grade failed: {exc})")
    print(f"supply {rep['supply']}  lowest {rep['lowest']}  scarce {rep['scarce'] or 'none'}")
    print(f"master: node {master} ({r['master']['dots']} dots: {r['master']['tiles']}), road {r['master']['road']}")
    print(f"        {_fmt_sim(_sim(a, master))}")

    print("\n-- each strategy's best corner, ranked by the simulation --")
    rows = []
    for name, s in rep["strategies"].items():
        ch = s["champion"]
        if ch is None:
            rows.append((name, None, None))
            continue
        rows.append((name, ch, _sim(a, ch["node"])))
    rows.sort(key=lambda x: -(x[2]["score"] if x[2] else -1))
    for name, ch, sim in rows:
        if ch is None:
            print(f"  {name:11} no eligible corner")
            continue
        flag = "  <== master" if ch["node"] == master else ""
        print(f"  {name:11} node {ch['node']:2} grade {ch['grade']:5}  {_fmt_sim(sim)}{flag}")
        print(f"              {ch['note']}")
        print(f"              {json.dumps(ch['features'])}")

    # Cross-strategy: highest champion grade should be the master (or close in sim).
    champs = [
        (name, s["champion"])
        for name, s in rep["strategies"].items()
        if s.get("champion") is not None
    ]
    if champs:
        champs.sort(key=lambda x: (-x[1]["grade"], x[0]))
        top_name, top_ch = champs[0]
        top_sim = _sim(a, top_ch["node"])
        master_sim = _sim(a, master)
        print("\n-- cross-strategy top grade --")
        print(f"  highest grade: {top_name} node {top_ch['node']} grade {top_ch['grade']}")
        if top_ch["node"] == master:
            print("  OK: top grade is the master")
        elif (
            top_sim
            and master_sim
            and abs(top_sim["score"] - master_sim["score"]) <= 0.04
        ):
            print(
                f"  CLOSE: top grade sims near master "
                f"({top_sim['score']:.3f} vs {master_sim['score']:.3f})"
            )
        else:
            print(
                f"  WANT: top grade on master node {master} "
                f"(or within ~0.04 sim score) — calibrate weights"
            )

    fit = rep.get("master_fit", {})
    print("\n-- the master's corner in every strategy --")
    for name, f in fit.items():
        if not f["eligible"]:
            print(f"  {name:11} not eligible")
        else:
            print(f"  {name:11} grade {f['grade']:5}  rank {f['rank']} of {f['of']}")
    hits = _hits(rep, master)
    if not hits:
        print("\n  MISS: the master's corner is no strategy's best corner. Either a strategy is missing,")
        print("  or a strategy's weights rank it too low. Look at what this corner does that the champions do not.")
    else:
        print(f"\n  HIT via: {', '.join(hits)}")

    print("\n-- inside each strategy: grade order vs simulation order (simulated corners only) --")
    for name, s in rep["strategies"].items():
        pts = []
        for node, grade in s["grades"].items():
            sim = _sim(a, int(node))
            if sim and sim["games"] >= 10:
                pts.append((int(node), grade, sim["score"], sim["games"]))
        if len(pts) < 2:
            print(f"  {name:11} fewer than 2 simulated corners")
            continue
        agree = total = 0
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if pts[i][1] == pts[j][1]:
                    continue
                total += 1
                agree += (pts[i][1] > pts[j][1]) == (pts[i][2] > pts[j][2])
        pts.sort(key=lambda p: -p[1])
        listing = ", ".join(f"{n}:{g:.0f}->{sc:.2f}" for n, g, sc, _ in pts)
        print(f"  {name:11} pairs in the same order {agree}/{total}   node:grade->score  {listing}")

    _adjust_hints(rep, a, master)


def tally() -> None:
    seen = Counter()
    picks = 0
    for e in _entries():
        rep = (e.get("analysis") or {}).get("strategies")
        if not rep:
            continue
        picks += 1
        master = e["result"]["master"]["node"]
        hits = _hits(rep, master)
        for h in hits or ["MISS"]:
            seen[h] += 1
    print(f"{picks} graded picks. Master corner was the best corner of:")
    for name, k in seen.most_common():
        print(f"  {name:11} {k}")


def _rebuild_pick1(entry: dict):
    """Fresh game at pick 1 for this logged board (seat order matched)."""
    from _investigate import rebuild_map
    from catan_openings.simulate import new_game

    map_ = rebuild_map(entry)
    want = [s.split("(")[1].rstrip(")") for s in entry["seats"]]
    for seed in range(5000):
        g = new_game(map_, seed=seed)
        if [c.value for c in g.state.colors] == want:
            return g
    raise RuntimeError("could not reproduce seat order")


def _regrade(entry: dict) -> dict:
    from catan_openings.master import legal_settlements
    from catan_openings.strategies import grade_board, master_fit

    if entry["pick"] != 1:
        raise ValueError("--regress currently supports pick-1 entries only")
    if entry.get("buildings_before"):
        raise ValueError("pick 1 with buildings_before set — unexpected")
    g = _rebuild_pick1(entry)
    color = g.state.current_color()
    legal = legal_settlements(g)
    rep = grade_board(g, color, entry["pick"], legal)
    master = entry["result"]["master"]["node"]
    rep["master_fit"] = master_fit(rep, master)
    return rep


def regress() -> None:
    """Re-grade every graded pick-1 with current weights; flag HIT/MISS and champ vs sim regressions."""
    graded = 0
    regressions = 0
    print(f"Re-grading against {HISTORY.name} with current strategy_weights.json\n")
    for i, e in enumerate(_entries()):
        a = e.get("analysis") or {}
        old = a.get("strategies")
        if not old:
            continue
        if e["pick"] != 1:
            print(f"line {i}: pick {e['pick']} skipped (regress is pick-1 only)")
            continue
        graded += 1
        master = e["result"]["master"]["node"]
        try:
            new = _regrade(e)
        except Exception as exc:
            print(f"line {i}: ERROR {exc}")
            regressions += 1
            continue
        old_hits = _hits(old, master)
        new_hits = _hits(new, master)
        old_hit, new_hit = bool(old_hits), bool(new_hits)
        problems = []
        if old_hit and not new_hit:
            problems.append(f"HIT->MISS (was {', '.join(old_hits)})")
        elif not old_hit and new_hit:
            problems.append(f"MISS->HIT via {', '.join(new_hits)}")
        elif old_hits != new_hits:
            problems.append(f"HIT paths {old_hits} -> {new_hits}")

        for name, s_new in new["strategies"].items():
            s_old = old["strategies"].get(name) or {}
            ch_new = (s_new.get("champion") or {}).get("node")
            ch_old = (s_old.get("champion") or {}).get("node")
            if ch_new == ch_old:
                continue
            # Old champ no longer eligible under new rules — expected when tightening gates.
            old_still = ch_old is not None and str(ch_old) in (s_new.get("grades") or {})
            sim_new = _sim(a, ch_new) if ch_new is not None else None
            sim_old = _sim(a, ch_old) if ch_old is not None else None
            if (
                old_still
                and sim_new
                and sim_old
                and sim_new["score"] + 1e-9 < sim_old["score"]
            ):
                problems.append(
                    f"{name} champ {ch_old}->{ch_new} worse sim "
                    f"{sim_old['score']:.3f}->{sim_new['score']:.3f}"
                )
            elif ch_new != ch_old:
                why = "old ineligible now" if ch_old and not old_still else "sim ok or missing"
                problems.append(f"{name} champ {ch_old}->{ch_new} ({why})")

        status = "OK" if not problems else "REGRESSION" if any(
            p.startswith("HIT->MISS") or "worse sim" in p for p in problems
        ) else "CHANGED"
        if status == "REGRESSION":
            regressions += 1
        print(
            f"line {i} board {e['board']} {e['time']} master {master}  "
            f"stored HIT={old_hit} ({','.join(old_hits) or '-'})  "
            f"now HIT={new_hit} ({','.join(new_hits) or '-'})  [{status}]"
        )
        for p in problems:
            print(f"         {p}")
        fit = new["master_fit"]
        bits = []
        for name, f in fit.items():
            if not f.get("eligible"):
                bits.append(f"{name}:ineligible")
            else:
                bits.append(f"{name}:{f['grade']}#{f['rank']}/{f['of']}")
        print(f"         master ranks now: {' | '.join(bits)}")

    print(f"\n{graded} graded pick-1 entries. Regressions: {regressions}")
    if regressions:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--line", type=int, default=-1)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--regress", action="store_true", help="re-grade history with current weights")
    args = parser.parse_args()
    if args.regress:
        regress()
    elif args.all:
        tally()
    else:
        review(_entry(args.line))


if __name__ == "__main__":
    main()
