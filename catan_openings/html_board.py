"""SVG/HTML board visualization."""

from __future__ import annotations

import html
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path

from catanatron.models.coordinate_system import Direction, UNIT_VECTORS, add
from catanatron.models.map import NodeRef, Port

from .board import GRID_ROWS

RESOURCE_COLORS = {
    "wood": "#1e8449",
    "brick": "#d35400",
    "ore": "#7f8c8d",
    "sheep": "#27ae60",
    "wheat": "#f4d03f",
    "desert": "#d4ac0d",
}

PORT_MARKER_COLORS = {
    "WOOD": "#1e8449",
    "BRICK": "#d35400",
    "ORE": "#7f8c8d",
    "SHEEP": "#27ae60",
    "WHEAT": "#f1c40f",
    "3:1": "#2980b9",
}

GRID_SVG_ROWS = [coords for _, coords in GRID_ROWS]
ROW_Y = [40, 126, 212, 298, 384]
ROW_X_START = [220, 170, 120, 170, 220]

_DIRECTION_OPPOSITE = {
    Direction.EAST: Direction.WEST,
    Direction.WEST: Direction.EAST,
    Direction.NORTHEAST: Direction.SOUTHWEST,
    Direction.SOUTHWEST: Direction.NORTHEAST,
    Direction.NORTHWEST: Direction.SOUTHEAST,
    Direction.SOUTHEAST: Direction.NORTHWEST,
}

PORT_OUTSET = 52.0
_PIXEL_DIR: dict[Direction, tuple[float, float]] = {}

# The SVG grid is catanatron's layout rotated by 60 degrees.
_NODE_OFFSETS = {
    NodeRef.NORTH: (50.0, -28.87),
    NodeRef.NORTHEAST: (50.0, 28.87),
    NodeRef.SOUTHEAST: (0.0, 57.73),
    NodeRef.SOUTH: (-50.0, 28.87),
    NodeRef.SOUTHWEST: (-50.0, -28.87),
    NodeRef.NORTHWEST: (0.0, -57.73),
}

PLAYER_COLORS = {
    "RED": "#e74c3c",
    "BLUE": "#2e86de",
    "WHITE": "#f5f6fa",
    "ORANGE": "#e67e22",
}


@dataclass
class BoardOverlay:
    buildings: dict[int, str] = field(default_factory=dict)
    roads: list[tuple[tuple[int, int], str]] = field(default_factory=list)
    recommended_node: int | None = None
    recommended_road: tuple[int, int] | None = None
    candidate_labels: dict[int, str] = field(default_factory=dict)
    heading: str = ""
    info_lines: list[str] = field(default_factory=list)
    refresh_seconds: int | None = None


def node_positions(map_) -> dict[int, tuple[float, float]]:
    positions: dict[int, tuple[float, float]] = {}
    for coord, tile in map_.land_tiles.items():
        center = _land_tile_center(coord)
        if center is None:
            continue
        for ref, node_id in tile.nodes.items():
            dx, dy = _NODE_OFFSETS[ref]
            positions.setdefault(node_id, (center[0] + dx, center[1] + dy))
    return positions


def _render_overlay(map_, overlay: BoardOverlay) -> list[str]:
    pos = node_positions(map_)
    parts: list[str] = []

    for (a, b), color in overlay.roads:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#1b2631" stroke-width="11" stroke-linecap="round" />'
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="7" stroke-linecap="round" />'
        )

    if overlay.recommended_road:
        a, b = overlay.recommended_road
        (x1, y1), (x2, y2) = pos[a], pos[b]
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="#f1c40f" stroke-width="8" stroke-dasharray="7,5" stroke-linecap="round" />'
        )

    for node_id, label in overlay.candidate_labels.items():
        x, y = pos[node_id]
        parts.append(
            f'<rect x="{x - 19:.1f}" y="{y - 27:.1f}" width="38" height="15" rx="4" '
            f'fill="#1b2631" opacity="0.85" />'
            f'<text x="{x:.1f}" y="{y - 16:.1f}" font-size="10" font-weight="bold" '
            f'fill="#f9e79f" text-anchor="middle">{html.escape(label)}</text>'
        )

    for node_id, color in overlay.buildings.items():
        x, y = pos[node_id]
        parts.append(
            f'<rect x="{x - 9:.1f}" y="{y - 9:.1f}" width="18" height="18" rx="3" '
            f'fill="{color}" stroke="#1b2631" stroke-width="2.5" />'
        )

    if overlay.recommended_node is not None:
        x, y = pos[overlay.recommended_node]
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="14" fill="none" stroke="#f1c40f" stroke-width="4">'
            '<animate attributeName="r" values="11;17;11" dur="1.4s" repeatCount="indefinite" />'
            "</circle>"
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="#f1c40f" />'
        )
    return parts


def _land_tile_center(coord: tuple[int, int, int]) -> tuple[float, float] | None:
    for r_idx, coords in enumerate(GRID_SVG_ROWS):
        if coord not in coords:
            continue
        c_idx = coords.index(coord)
        x = ROW_X_START[r_idx] + c_idx * 100 + 50
        y = ROW_Y[r_idx] + 57.73
        return float(x), float(y)
    return None


def _pixel_unit(direction: Direction) -> tuple[float, float]:
    if direction in _PIXEL_DIR:
        return _PIXEL_DIR[direction]
    origin = _land_tile_center((0, 0, 0))
    neighbor = _land_tile_center(add((0, 0, 0), UNIT_VECTORS[direction]))
    if origin and neighbor:
        dx, dy = neighbor[0] - origin[0], neighbor[1] - origin[1]
        length = (dx * dx + dy * dy) ** 0.5
        unit = (dx / length, dy / length)
    else:
        unit = (0.0, -1.0)
    _PIXEL_DIR[direction] = unit
    return unit


def _port_screen_xy(
    port_coord: tuple[int, int, int], port_direction: Direction
) -> tuple[float, float] | None:
    """Place harbour badge outside the touching land hex (map geometry → screen)."""
    land_coord = add(port_coord, UNIT_VECTORS[port_direction])
    center = _land_tile_center(land_coord)
    if center is None:
        return None
    outward = _DIRECTION_OPPOSITE[port_direction]
    ux, uy = _pixel_unit(outward)
    return center[0] + ux * PORT_OUTSET, center[1] + uy * PORT_OUTSET


def _normalize_resource_name(tile) -> str:
    res_raw = str(tile.resource).lower() if tile and tile.resource else "desert"
    for name in ("brick", "ore", "sheep", "wheat", "wood"):
        if name in res_raw:
            return name
    return "desert"


def _port_label(resource) -> str:
    if resource is None:
        return "3:1"
    return str(resource)


def _iter_physical_ports(port_coords: dict[int, tuple[int, int, int]], map_):
    for port in sorted(map_.ports_by_id.values(), key=lambda p: p.id):
        coord = port_coords.get(port.id)
        if coord is None:
            continue
        pos = _port_screen_xy(coord, port.direction)
        if pos is None:
            continue
        yield _port_label(port.resource), pos[0], pos[1]


def render_html(
    map_,
    *,
    title: str = "Catan board — opening analysis",
    overlay: BoardOverlay | None = None,
) -> str:
    port_coords_by_id = {
        tile.id: coord
        for coord, tile in map_.tiles.items()
        if isinstance(tile, Port)
    }
    refresh = (
        f'<meta http-equiv="refresh" content="{overlay.refresh_seconds}">'
        if overlay and overlay.refresh_seconds
        else ""
    )
    parts = [
        """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  """
        + refresh
        + """
  <title>"""
        + title
        + """</title>
  <style>
    body { background: #1b4f72; font-family: Arial, sans-serif; display: flex; flex-direction: row;
           align-items: center; justify-content: center; min-height: 100vh; margin: 0; color: #fff; gap: 30px; }
    .board-container { background: #24658c; border-radius: 40px; padding: 30px;
           box-shadow: 0 15px 35px rgba(0,0,0,0.4); border: 4px solid #154360; }
  .sidebar { background: #154360; padding: 22px; border-radius: 20px; border: 3px solid #24658c;
             width: 320px; }
  .sidebar h3 { margin-top: 0; font-size: 16px; border-bottom: 2px solid #2980b9; color: #f39c12; }
  .legend-row { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; font-size: 13px; }
  .legend-circle { width: 14px; height: 14px; border-radius: 50%; border: 2px solid #fff; }
  h2 { text-align: center; font-size: 20px; }
  </style>
</head>
<body>
  <div>
    <h2>"""
        + title
        + """</h2>
    <div class="board-container">
      <svg width="740" height="680" viewBox="0 0 740 680">
        <defs>
          <polygon id="hex" points="50,0 100,28.87 100,86.6 50,115.47 0,86.6 0,28.87" />
        </defs>"""
    ]

    for r_idx, coords in enumerate(GRID_SVG_ROWS):
        y = ROW_Y[r_idx]
        x_start = ROW_X_START[r_idx]
        for c_idx, coord in enumerate(coords):
            t = map_.land_tiles.get(coord)
            res_name = _normalize_resource_name(t)
            fill = RESOURCE_COLORS.get(res_name, "#d4ac0d")
            x = x_start + c_idx * 100
            num = t.number if t and t.number else None
            parts.append(
                f'<g transform="translate({x}, {y})">'
                f'<use href="#hex" fill="{fill}" stroke="#154360" stroke-width="2.5" />'
            )
            if num:
                is_red = num in (6, 8)
                tc = "#c0392b" if is_red else "#2c3e50"
                ring = "#c0392b" if is_red else "#b9770e"
                fs = "18" if is_red else "16"
                parts.append(
                    f'<circle cx="50" cy="57.73" r="20" fill="#fdfefe" stroke="{ring}" stroke-width="2" />'
                    f'<text x="50" y="63" font-size="{fs}" font-weight="bold" fill="{tc}" text-anchor="middle">{num}</text>'
                )
            else:
                parts.append(
                    '<text x="50" y="63" font-size="13" font-weight="bold" fill="#5b4606" text-anchor="middle">Desert</text>'
                )
            parts.append("</g>")

    for label, ox, oy in _iter_physical_ports(port_coords_by_id, map_):
        color = PORT_MARKER_COLORS.get(label, PORT_MARKER_COLORS["3:1"])
        short = label if label == "3:1" else label[:3]
        parts.append(
            f'<circle cx="{ox:.1f}" cy="{oy:.1f}" r="14" fill="{color}" stroke="#fff" stroke-width="2" />'
            f'<text x="{ox:.1f}" y="{oy + 4:.1f}" font-size="9" font-weight="bold" fill="#fff" text-anchor="middle">{short}</text>'
        )

    info_html = ""
    if overlay is not None:
        parts.extend(_render_overlay(map_, overlay))
        lines = "".join(f"<li>{html.escape(line)}</li>" for line in overlay.info_lines)
        info_html = (
            f"<h3>{html.escape(overlay.heading)}</h3>"
            f'<ul style="font-size:12px;line-height:1.5;padding-left:16px">{lines}</ul>'
        )

    parts.append(
        """
      </svg>
    </div>
  </div>
  <div class="sidebar">"""
        + info_html
        + """
    <h3>Ports &amp; pips</h3>
    <p style="font-size:12px;line-height:1.5">Red numbers are 6 and 8. Nine harbours sit just outside the coastal land hex that touches each port (fixed map slots). Terminal lists node IDs.</p>
    <div class="legend-row"><div class="legend-circle" style="background:#1e8449"></div>Wood</div>
    <div class="legend-row"><div class="legend-circle" style="background:#d35400"></div>Brick</div>
    <div class="legend-row"><div class="legend-circle" style="background:#27ae60"></div>Sheep</div>
    <div class="legend-row"><div class="legend-circle" style="background:#f1c40f"></div>Wheat</div>
    <div class="legend-row"><div class="legend-circle" style="background:#7f8c8d"></div>Ore</div>
    <div class="legend-row"><div class="legend-circle" style="background:#2980b9"></div>3:1</div>
  </div>
</body>
</html>"""
    )
    return "".join(parts)


def board_geometry(map_) -> dict:
    """Everything the interactive page needs to draw the board, in SVG coordinates."""
    tiles = []
    for r_idx, coords in enumerate(GRID_SVG_ROWS):
        for c_idx, coord in enumerate(coords):
            t = map_.land_tiles.get(coord)
            res = _normalize_resource_name(t)
            tiles.append({
                "x": ROW_X_START[r_idx] + c_idx * 100,
                "y": ROW_Y[r_idx],
                "fill": RESOURCE_COLORS.get(res, "#d4ac0d"),
                "resource": res,
                "number": t.number if t and t.number else None,
            })
    port_coords_by_id = {
        tile.id: coord for coord, tile in map_.tiles.items() if isinstance(tile, Port)
    }
    ports = [
        {
            "label": label,
            "short": label if label == "3:1" else label[:3],
            "x": round(ox, 1),
            "y": round(oy, 1),
            "color": PORT_MARKER_COLORS.get(label, PORT_MARKER_COLORS["3:1"]),
        }
        for label, ox, oy in _iter_physical_ports(port_coords_by_id, map_)
    ]
    nodes = {str(n): [round(x, 1), round(y, 1)] for n, (x, y) in node_positions(map_).items()}
    edges = sorted({tuple(sorted(e)) for t in map_.land_tiles.values() for e in t.edges.values()})
    return {"tiles": tiles, "ports": ports, "nodes": nodes, "edges": [list(e) for e in edges]}


def write_and_open(
    map_,
    output: Path,
    *,
    open_browser: bool = True,
    overlay: BoardOverlay | None = None,
    title: str = "Catan board — opening analysis",
) -> Path:
    output = output.resolve()
    output.write_text(render_html(map_, title=title, overlay=overlay), encoding="utf-8")
    if open_browser:
        webbrowser.open(output.as_uri())
    return output