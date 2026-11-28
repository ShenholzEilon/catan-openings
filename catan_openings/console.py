"""Terminal output for board layout and opening analysis."""

from __future__ import annotations

from catanatron.models.board import get_edges
from catanatron.models.map import NUM_NODES

from .board import GRID_ROWS, build_port_map, pip_score
from .opening import Seat1Recommendation


def print_board_ascii(map_) -> None:
    print("=" * 60)
    print("            CATAN BOARD LAYOUT")
    print("=" * 60)
    for r_idx, coords in GRID_ROWS:
        parts = []
        for coord in coords:
            t = map_.land_tiles.get(coord)
            if t:
                res = str(t.resource)[:3] if t.resource else "DES"
                num = str(t.number) if t.number else "ROB"
                parts.append(f"[{res:3s} {num:2s}]  ")
            else:
                parts.append("[      ]  ")
        indent = " " * (abs(r_idx) * 3)
        print(indent + "".join(parts))

    print("=" * 60)
    print("PORTS:")
    for res, nodes in map_.port_nodes.items():
        name = res if res else "3:1 GENERIC"
        print(f" * Port {name!s:12s} -> Nodes: {sorted(nodes)}")
    print("=" * 60)


def print_node_analysis(nodes_data: list[dict]) -> None:
    print("\n--- ALL LAND NODES (pip score = P(6)+P(7)+... on adjacent numbers) ---")
    for n in nodes_data:
        res_str = ", ".join(n["tiles"])
        print(
            f"Node {n['id']:2d} | Score: {n['score']:.3f} | Port: {n['port']:5s} | {res_str}"
        )

    by_score = sorted(nodes_data, key=lambda x: x["score"], reverse=True)

    print("\n--- NODES ON PORTS (sorted by pip score) ---")
    for n in (x for x in by_score if x["port"] != "-"):
        res_str = ", ".join(n["tiles"])
        print(
            f"Node {n['id']:2d} | Score: {n['score']:.3f} | Port: {n['port']:5s} | {res_str}"
        )

    print("\n--- TOP 10 NODES BY PIP SCORE ---")
    for n in by_score[:10]:
        res_str = ", ".join(n["tiles"])
        print(
            f"Node {n['id']:2d} | Score: {n['score']:.3f} | Port: {n['port']:5s} | {res_str}"
        )


def _format_adjacent_tiles(map_, node_id: int) -> str:
    tiles = map_.adjacent_tiles.get(node_id, [])
    if not tiles:
        return "(none)"
    parts = []
    for t in tiles:
        if t.resource is None:
            parts.append("DESERT(ROB)")
        elif t.number is None:
            parts.append(f"{t.resource}(ROB)")
        else:
            parts.append(f"{t.resource}({t.number})")
    return ", ".join(parts)


def _format_node_production(map_, node_id: int) -> str:
    counter = map_.node_production.get(node_id)
    if not counter:
        return "(none)"
    items = sorted(counter.items(), key=lambda x: (-x[1], str(x[0])))
    return ", ".join(f"{res}={prob:.4f}" for res, prob in items)


def print_catanatron_nodes_full(map_) -> None:
    """All NUM_NODES vertices with catanatron caches (land, tiles, production, ports)."""
    port_map = build_port_map(map_)
    edges = get_edges(map_.land_nodes)
    degree: dict[int, int] = {i: 0 for i in range(NUM_NODES)}
    for a, b in edges:
        if a in degree:
            degree[a] += 1
        if b in degree:
            degree[b] += 1

    print("\n" + "=" * 60)
    print(f"--- CATANATRON FULL NODE DUMP (0 .. {NUM_NODES - 1}) ---")
    print("land=buildable | deg=edges on land graph | pip=sum of number probs")
    print("production = catanatron map.node_production (resource roll expectations)")
    print("=" * 60)

    for node_id in range(NUM_NODES):
        on_land = node_id in map_.land_nodes
        port = port_map.get(node_id, "-")
        adj = _format_adjacent_tiles(map_, node_id)
        production = _format_node_production(map_, node_id)
        pip = pip_score(node_id, map_) if on_land else 0.0
        deg = degree.get(node_id, 0)
        print(
            f"Node {node_id:2d} | land={str(on_land):5s} | deg={deg} | port={port:5s} | "
            f"pip={pip:.3f} | tiles: {adj}"
        )
        print(f"         production: {production}")

    print("=" * 60)
    print(
        f"Summary: land_nodes={len(map_.land_nodes)} "
        f"land_tiles={len(map_.land_tiles)} ports={len(map_.ports_by_id)}"
    )


def print_seat1_recommendation(rec: Seat1Recommendation) -> None:
    a, b = rec.road
    print("\n" + "=" * 60)
    print("--- SEAT 1 (FIRST PICK) - MASTER-STYLE OPENING ---")
    print("=" * 60)
    print(f"First settlement : Node {rec.settlement}")
    print(f"First road       : Edge ({a}, {b})")
    print(f"Targets 2nd home : Node {rec.second_settlement} (via that road)")
    print(
        f"Scores           : settlement={rec.settlement_score:.3f} | "
        f"pair={rec.pair_score:.3f} | "
        f"pick value (pair - deny)={rec.deny_adjusted:.3f}"
    )
    print("\nWhy:")
    for line in rec.reasons:
        print(f"  - {line}")
    if rec.runner_ups:
        print("\nRunner-up settlements (same heuristic):")
        for node, val in rec.runner_ups:
            print(f"  Node {node:2d} | pick value={val:.3f}")
    print("=" * 60)