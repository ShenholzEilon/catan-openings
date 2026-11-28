"""Board generation and node scoring for teaching openings."""

from __future__ import annotations

from catanatron.models.board import Board
from catanatron.models.map import build_dice_probas

# Standard 19-hex layout rows (cube coordinates) for terminal / SVG rendering.
GRID_ROWS: list[tuple[int, list[tuple[int, int, int]]]] = [
    (2, [(-2, 2, 0), (-1, 2, -1), (0, 2, -2)]),
    (1, [(-2, 1, 1), (-1, 1, 0), (0, 1, -1), (1, 1, -2)]),
    (0, [(-2, 0, 2), (-1, 0, 1), (0, 0, 0), (1, 0, -1), (2, 0, -2)]),
    (-1, [(-1, -1, 2), (0, -1, 1), (1, -1, 0), (2, -1, -1)]),
    (-2, [(0, -2, 2), (1, -2, 1), (2, -2, 0)]),
]

DICE_PROBAS = build_dice_probas()


def is_valid_board(map_) -> bool:
    """Avoid adjacent 6 and 8 tiles (common house rule)."""
    for _coord, t1 in map_.land_tiles.items():
        if t1.number not in (6, 8):
            continue
        q, r, s = _coord
        neighbors = [
            (q + 1, r - 1, s),
            (q + 1, r, s - 1),
            (q, r + 1, s - 1),
            (q - 1, r + 1, s),
            (q - 1, r, s + 1),
            (q, r - 1, s + 1),
        ]
        for n_coord in neighbors:
            t2 = map_.land_tiles.get(n_coord)
            if t2 and t2.number in (6, 8):
                return False
    return True


def random_valid_board(max_attempts: int = 100) -> Board:
    for _ in range(max_attempts):
        board = Board()
        if is_valid_board(board.map):
            return board
    return Board()


def pip_score(node_id: int, map_) -> float:
    """Expected dice hits per roll on this vertex (sum of number probabilities)."""
    tiles = map_.adjacent_tiles[node_id]
    return sum(DICE_PROBAS.get(t.number, 0) for t in tiles if t.number)


def port_label(resource) -> str:
    if resource is None:
        return "3:1"
    return str(resource).split(".")[-1] if "." in str(resource) else str(resource)


def build_port_map(map_) -> dict[int, str]:
    out: dict[int, str] = {}
    for res, node_ids in map_.port_nodes.items():
        label = port_label(res)
        for nid in node_ids:
            out[nid] = label
    return out


def collect_node_stats(map_):
    port_map = build_port_map(map_)
    nodes_data = []
    for nid in sorted(map_.land_nodes):
        score = pip_score(nid, map_)
        tiles = map_.adjacent_tiles[nid]
        tiles_str = [
            f"{t.resource}({t.number})" if t.number else f"{t.resource}(ROB)"
            for t in tiles
            if t.resource is not None
        ]
        if not tiles_str:
            tiles_str = ["DESERT(ROB)"]
        nodes_data.append(
            {
                "id": nid,
                "score": score,
                "tiles": tiles_str,
                "port": port_map.get(nid, "-"),
            }
        )
    return nodes_data