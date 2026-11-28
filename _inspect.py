import json

from catanatron.models.board import STATIC_GRAPH as G

entry = json.loads(open("trainer_history.jsonl", encoding="utf-8").read().splitlines()[-1])
n = entry["nodes"]
r = entry["result"]
a = entry.get("analysis")


def show(k):
    i = n[str(k)]
    return f"{k}: {i['tiles']} ({i['dots']}d) port={i['port']}"


print(entry["time"], "board", entry["board"], "pick", entry["pick"], "seats", entry["seats"])
print("verdict", r["verdict"])
print("master", r["master"], "user", r["user"])
if r.get("why"):
    print("--- why", *r["why"], sep="\n  ")
if r.get("road_why"):
    print("--- road", *r["road_why"], sep="\n  ")
strats = (entry.get("analysis") or {}).get("strategies")
if strats:
    print("--- strategies")
    for name, s in strats["strategies"].items():
        ch = s.get("champion")
        if not ch:
            print(f"  {name}: none")
        else:
            hit = " <== master" if ch["node"] == r["master"]["node"] else ""
            print(f"  {name}: node {ch['node']} grade {ch['grade']}{hit} | {ch['note']}")
if r.get("lesson"):
    print("lesson:", r["lesson"])
print("--- candidates")
for c in r["candidates"]:
    print(f"  {c['node']:>3} {c['dots']:>2}d win {c['win']:.0%} vp {c['avg_vp']:.1f} g{c['games']} fin={c['finalist']} "
          f"tied={c['tied']} yours={c['yours']} port={c['port']} | {c['tiles']} | {','.join(c['tags'])}")
supply = {}
for res, num in entry["tiles"]:
    if num:
        supply[res] = supply.get(res, 0) + (6 - abs(7 - num))
print("supply", supply)
m = r["master"]["node"]
print("neighbors of master:", *(show(k) for k in G.neighbors(m)), sep="\n  ")
u = r["user"]["node"]
if u is not None and u != m:
    print("neighbors of user:", *(show(k) for k in G.neighbors(u)), sep="\n  ")
top = sorted(n, key=lambda k: -n[k]["dots"])[:12]
print("top corners:", *(show(int(k)) for k in top), sep="\n  ")
if a:
    print("--- analysis, color", a["color"], "chosen_road", a.get("chosen_road"), "roads_tested", a.get("roads_tested"))
    for node, s in a["corners"].items():
        print(f"  corner {node}: games {s['games']} score {s.get('score')} winners {s['winners']} "
              f"roads {s.get('roads')} first_new {s.get('first_new_settlement')}")
        for st in s["setups"]:
            print(f"     {st['count']}x {st['settlements']}")
    p = a["projection"]
    print("  projection opp settlements:", p["opponent_settlements"])
