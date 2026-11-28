"""Rebuild a fixed World Cup / human board and seat order for calibration."""

from __future__ import annotations

from catanatron.game import Game
from catanatron.models.board import Board
from catanatron.models.coordinate_system import UNIT_VECTORS, Direction, add
from catanatron.models.enums import ActionType
from catanatron.models.map import BASE_MAP_TEMPLATE, CatanMap, LandTile, Port, Water
from .board import GRID_ROWS, build_port_map
from .master import node_dots, node_tiles_text
from .simulate import new_game

LAND_RESOURCES = ("wood", "brick", "sheep", "wheat", "ore", "desert")
PORT_LABELS = ("WOOD", "BRICK", "SHEEP", "WHEAT", "ORE", "3:1")
SEAT_COLORS = ("RED", "BLUE", "WHITE", "ORANGE")
N_TILES = 19
N_PORTS = 9

# Standard BASE_MAP_TEMPLATE harbour positions (port id order = topology Port order).
_STANDARD_PORT_COORDS: list[tuple[tuple[int, int, int], Direction]] = [
    (coord, tile_type[1])
    for coord, tile_type in BASE_MAP_TEMPLATE.topology.items()
    if isinstance(tile_type, tuple)
]


def _land_coords() -> set[tuple[int, int, int]]:
    return {c for c, t in BASE_MAP_TEMPLATE.topology.items() if t is LandTile}


def _water_layer_coords() -> list[tuple[int, int, int]]:
    return [
        c
        for c, t in BASE_MAP_TEMPLATE.topology.items()
        if t is Water or isinstance(t, tuple)
    ]


def coastal_harbor_slots() -> list[dict]:
    """Every place a harbour can sit: each water hex × each land-facing direction.

    Two slots can share a water hex; only one may be occupied (one Port tile per hex).
    """
    land = _land_coords()
    slots = []
    for coord in _water_layer_coords():
        for d in Direction:
            if add(coord, UNIT_VECTORS[d]) not in land:
                continue
            slots.append(
                {
                    "id": len(slots),
                    "coord": list(coord),
                    "direction": d.name,
                    "standard": (coord, d) in _STANDARD_PORT_COORDS,
                }
            )
    return slots


_COASTAL_SLOTS = coastal_harbor_slots()
_SLOT_BY_ID = {s["id"]: s for s in _COASTAL_SLOTS}
_STANDARD_SLOT_IDS = [
    next(
        s["id"]
        for s in _COASTAL_SLOTS
        if tuple(s["coord"]) == coord and s["direction"] == direction.name
    )
    for coord, direction in _STANDARD_PORT_COORDS
]


def normalize_port_label(label) -> str:
    if label in (None, "3:1"):
        return "3:1"
    lab = str(label).upper()
    if lab not in PORT_LABELS:
        raise ValueError(f"unknown port label {label!r}")
    return lab


def parse_port_placements(ports) -> list[dict]:
    """Accept legacy 9-label lists or ``[{slot, label}, ...]`` placements."""
    if not isinstance(ports, list) or not ports:
        raise ValueError("ports must be a non-empty list")

    if isinstance(ports[0], str) or ports[0] is None:
        if len(ports) != N_PORTS:
            raise ValueError(f"legacy ports need {N_PORTS} labels, got {len(ports)}")
        return [
            {"slot": slot_id, "label": normalize_port_label(label)}
            for slot_id, label in zip(_STANDARD_SLOT_IDS, ports)
        ]

    out = []
    seen_slots: set[int] = set()
    seen_coords: set[tuple[int, int, int]] = set()
    for raw in ports:
        if not isinstance(raw, dict) or "slot" not in raw or "label" not in raw:
            raise ValueError("port placement must be {slot, label}")
        slot_id = int(raw["slot"])
        if slot_id not in _SLOT_BY_ID:
            raise ValueError(f"unknown harbour slot {slot_id}")
        if slot_id in seen_slots:
            raise ValueError(f"duplicate harbour slot {slot_id}")
        coord = tuple(_SLOT_BY_ID[slot_id]["coord"])
        if coord in seen_coords:
            raise ValueError(
                f"harbour slots on the same sea hex conflict (slot {slot_id}); "
                "pick only one facing per hex"
            )
        seen_slots.add(slot_id)
        seen_coords.add(coord)
        out.append({"slot": slot_id, "label": normalize_port_label(raw["label"])})
    if len(out) > N_PORTS:
        raise ValueError(f"at most {N_PORTS} ports, got {len(out)}")
    return out


def harbor_slots_geometry() -> list[dict]:
    """Screen positions for every possible harbour slot (for the calibrate UI)."""
    from .html_board import PORT_MARKER_COLORS, _port_screen_xy

    out = []
    for s in _COASTAL_SLOTS:
        coord = tuple(s["coord"])
        direction = Direction[s["direction"]]
        pos = _port_screen_xy(coord, direction)
        if pos is None:
            continue
        out.append(
            {
                **s,
                "x": round(pos[0], 1),
                "y": round(pos[1], 1),
                "color": PORT_MARKER_COLORS["3:1"],
            }
        )
    return out


def rebuild_map(tiles: list, ports: list, *, nodes: dict | None = None):
    """Build a CatanMap from land tiles + harbour placements (any coastal slot)."""
    if len(tiles) != N_TILES:
        raise ValueError(f"need {N_TILES} land tiles, got {len(tiles)}")
    placements = parse_port_placements(ports)

    map_ = Board().map
    coords = [c for _, row in GRID_ROWS for c in row]
    for coord, tile in zip(coords, tiles):
        if not isinstance(tile, (list, tuple)) or len(tile) != 2:
            raise ValueError(f"tile must be [resource, number], got {tile!r}")
        res, num = tile
        res_l = None if res is None else str(res).lower()
        if res_l not in LAND_RESOURCES:
            raise ValueError(f"unknown land resource {res!r}")
        t = map_.land_tiles[coord]
        t.resource = None if res_l == "desert" else res_l.upper()
        t.number = None if res_l == "desert" else num
        if res_l == "desert" and num not in (None, 0):
            raise ValueError("desert tiles must have number null")
        if res_l != "desert" and num not in (2, 3, 4, 5, 6, 8, 9, 10, 11, 12):
            raise ValueError(f"bad number {num!r} on {res_l}")

    # Clear every sea hex to Water, then place Ports at chosen coastal slots.
    tile_map = dict(map_.tiles)
    for coord in _water_layer_coords():
        old = tile_map[coord]
        tile_map[coord] = Water(old.nodes, old.edges)

    for port_id, placement in enumerate(placements):
        slot = _SLOT_BY_ID[placement["slot"]]
        coord = tuple(slot["coord"])
        direction = Direction[slot["direction"]]
        base = tile_map[coord]
        resource = None if placement["label"] == "3:1" else placement["label"]
        tile_map[coord] = Port(port_id, resource, direction, base.nodes, base.edges)

    new = CatanMap.from_tiles(tile_map)
    if nodes:
        bad = [
            n
            for n, info in nodes.items()
            if node_tiles_text(new, int(n)) != info["tiles"] or node_dots(new, int(n)) != info["dots"]
        ]
        if bad:
            raise ValueError(f"map mismatch at nodes {bad[:5]}")
    return new


def parse_seats(seats: list[str]) -> list[str]:
    """Normalize seat colors to RED/BLUE/WHITE/ORANGE in player-1..4 order."""
    if len(seats) != 4:
        raise ValueError("need exactly 4 seats")
    out = []
    for s in seats:
        raw = str(s)
        if "(" in raw and raw.endswith(")"):
            raw = raw.split("(")[1].rstrip(")")
        color = raw.strip().upper()
        if color not in SEAT_COLORS:
            raise ValueError(f"unknown seat color {s!r}")
        out.append(color)
    if len(set(out)) != 4:
        raise ValueError("seat colors must be unique")
    return out


def game_with_seat_order(map_, seats: list[str], *, max_tries: int = 5000) -> Game:
    """Return a fresh pick-1 game whose seating matches ``seats`` (P1..P4 color names)."""
    want = parse_seats(seats)
    for seed in range(max_tries):
        g = new_game(map_, seed=seed)
        if [c.value for c in g.state.colors] == want:
            return g
    raise RuntimeError(f"could not reproduce seat order {want}")


def apply_human_settlement(
    game: Game, node: int, road: tuple[int, int] | list[int] | None = None
) -> tuple[int, int]:
    """Place the human settlement + road. Uses ``road`` when given; else bot chooses."""
    settle = next(
        (a for a in game.playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT and a.value == node),
        None,
    )
    if settle is None:
        legal = sorted(a.value for a in game.playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT)
        raise ValueError(f"settlement {node} not legal now; legal={legal}")
    game.execute(settle)
    roads = [a for a in game.playable_actions if a.action_type == ActionType.BUILD_ROAD]
    if not roads:
        raise ValueError(f"no legal road after settling {node}")
    want = tuple(sorted(road)) if road is not None else None
    if want is not None:
        road_action = next((a for a in roads if tuple(sorted(a.value)) == want), None)
        if road_action is None:
            legal = sorted(tuple(sorted(a.value)) for a in roads)
            raise ValueError(f"road {want} not legal after settling {node}; legal={legal}")
    else:
        road_action = game.state.current_player().decide(game, roads)
        if road_action.action_type != ActionType.BUILD_ROAD:
            road_action = roads[0]
    game.execute(road_action)
    return tuple(sorted(road_action.value))


def node_info_for_map(map_) -> dict[str, dict]:
    port_map = build_port_map(map_)
    return {
        str(n): {
            "tiles": node_tiles_text(map_, n),
            "dots": node_dots(map_, n),
            "port": port_map.get(n),
        }
        for n in sorted(map_.land_nodes)
    }


def ports_payload_from_map(map_) -> list[dict]:
    """Export current ports as ``[{slot, label}, ...]`` for the calibrate UI."""
    coord_by_id = {tile.id: coord for coord, tile in map_.tiles.items() if isinstance(tile, Port)}
    out = []
    for port in sorted(map_.ports_by_id.values(), key=lambda p: p.id):
        coord = coord_by_id[port.id]
        slot_id = next(
            s["id"]
            for s in _COASTAL_SLOTS
            if tuple(s["coord"]) == coord and s["direction"] == port.direction.name
        )
        label = "3:1" if port.resource is None else str(port.resource)
        out.append({"slot": slot_id, "label": label})
    return out


def blank_template_board() -> dict:
    """Editable starter: random valid board exported as tiles/ports/geometry."""
    from .board import random_valid_board
    from .html_board import board_geometry

    map_ = random_valid_board().map
    geo = board_geometry(map_)
    ports = ports_payload_from_map(map_)
    return {
        "tiles": [[t["resource"], t["number"]] for t in geo["tiles"]],
        "ports": ports,
        "harbor_slots": harbor_slots_geometry(),
        "geometry": geo,
        "nodes": node_info_for_map(map_),
        "seats": list(SEAT_COLORS),
    }
