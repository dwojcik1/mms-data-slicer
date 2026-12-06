"""
Diagrams for the mission dialog, drawn in code so they stay sharp at any size
and follow the app's colours.
"""

import numpy as np

INK = "#ededed"
MUTED = "#85858b"
LINE = "rgba(237,237,237,0.28)"
ACCENT = "#8aaef5"
ACCENT_2 = "#f0b264"

W, H = 360, 220
SCALE = 8.0           # px per Earth radius
EARTH_X, EARTH_Y = 128.0, 104.0


def _pt(x_re: float, y_re: float):
    """GSE-like plane, Sun to the left: +x (sunward) maps to the left."""
    return EARTH_X - x_re * SCALE, EARTH_Y - y_re * SCALE


def _path(xs, ys) -> str:
    pts = [_pt(x, y) for x, y in zip(xs, ys)]
    return "M" + " L".join(f"{px:.1f},{py:.1f}" for px, py in pts)


def _orbit(apogee: float, perigee: float, sunward: bool) -> str:
    a = (apogee + perigee) / 2
    b = np.sqrt(apogee * perigee)
    c = a - perigee
    t = np.linspace(0, 2 * np.pi, 120)
    x = a * np.cos(t) + (c if sunward else -c)
    y = b * np.sin(t)
    return _path(x, y) + " Z"


def _boundary(standoff: float, flare: float, x_min: float = -26) -> str:
    """Conic boundary r = r0 (2 / (1 + cos θ))^flare, a standard magnetopause/bow shock shape."""
    theta = np.linspace(-2.3, 2.3, 120)
    r = standoff * (2 / (1 + np.cos(theta))) ** flare
    x, y = r * np.cos(theta), r * np.sin(theta)
    keep = x >= x_min
    return _path(x[keep], y[keep])


def orbit_svg() -> str:
    p1 = _orbit(12, 1.2, sunward=True)
    p2 = _orbit(25, 1.2, sunward=False)
    mp = _boundary(10, 0.58)
    bs = _boundary(13.5, 0.9)
    l1x, l1y = _pt(9.5, -5.6)
    l2x, l2y = _pt(-14.0, -7.4)
    return f"""
<svg viewBox="0 0 {W} {H}" role="img" aria-label="MMS orbit phases in the ecliptic plane" class="mission-svg">
  <path d="{bs}" fill="none" stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>
  <path d="{mp}" fill="none" stroke="{LINE}" stroke-width="1.2"/>
  <path d="{p1}" fill="none" stroke="{ACCENT}" stroke-width="1.6"/>
  <path d="{p2}" fill="none" stroke="{ACCENT_2}" stroke-width="1.6"/>
  <circle cx="{EARTH_X}" cy="{EARTH_Y}" r="{SCALE * 1.0:.1f}" fill="#3b5b8f"/>
  <path d="M{EARTH_X:.1f},{EARTH_Y - SCALE:.1f} A{SCALE:.1f},{SCALE:.1f} 0 0 1 {EARTH_X:.1f},{EARTH_Y + SCALE:.1f} Z" fill="#1c2433"/>
  <path d="M30,16 l-18,0 m0,0 l4,-3 m-4,3 l4,3" stroke="{MUTED}" stroke-width="1" fill="none"/>
  <text x="34" y="19.5" fill="{MUTED}" font-size="10">to the Sun</text>
  <text x="{l1x:.1f}" y="{l1y:.1f}" fill="{ACCENT}" font-size="10.5">Phase 1, dayside</text>
  <text x="{l1x:.1f}" y="{l1y + 13:.1f}" fill="{MUTED}" font-size="10">apogee 12 R<tspan baseline-shift="sub" font-size="7">E</tspan></text>
  <text x="{l2x:.1f}" y="{l2y:.1f}" fill="{ACCENT_2}" font-size="10.5">Phase 2, magnetotail</text>
  <text x="{l2x:.1f}" y="{l2y + 13:.1f}" fill="{MUTED}" font-size="10">apogee 25 R<tspan baseline-shift="sub" font-size="7">E</tspan></text>
  <text x="{_pt(4, 12.2)[0]:.1f}" y="{_pt(4, 12.2)[1]:.1f}" fill="{MUTED}" font-size="9.5">magnetopause</text>
  <text x="{_pt(12.6, -10.5)[0]:.1f}" y="{_pt(12.6, -10.5)[1]:.1f}" fill="{MUTED}" font-size="9.5">bow shock</text>
</svg>"""


def formation_svg() -> str:
    # A regular tetrahedron seen slightly from above; MMS4 sits behind the front face
    v = {1: (180, 34), 2: (92, 172), 3: (268, 172), 4: (196, 128)}
    front = [(1, 2), (1, 3), (2, 3)]
    back = [(1, 4), (2, 4), (3, 4)]
    lines = "".join(
        f'<line x1="{v[a][0]}" y1="{v[a][1]}" x2="{v[b][0]}" y2="{v[b][1]}" stroke="{LINE}" stroke-width="1.2"/>'
        for a, b in front
    ) + "".join(
        f'<line x1="{v[a][0]}" y1="{v[a][1]}" x2="{v[b][0]}" y2="{v[b][1]}" stroke="{LINE}" stroke-width="1" stroke-dasharray="3 4"/>'
        for a, b in back
    )
    offsets = {1: (0, -12, "middle"), 2: (-12, 4, "end"), 3: (12, 4, "start"), 4: (12, -6, "start")}
    craft = ""
    for k, (x, y) in v.items():
        dx, dy, anchor = offsets[k]
        craft += (
            f'<rect x="{x - 6}" y="{y - 4}" width="12" height="8" rx="2" fill="#19191b" stroke="{ACCENT}" stroke-width="1.4"/>'
            f'<text x="{x + dx}" y="{y + dy}" fill="{INK}" font-size="10.5" text-anchor="{anchor}">MMS{k}</text>'
        )
    return f"""
<svg viewBox="0 0 {W} {H}" role="img" aria-label="Tetrahedral formation of the four MMS spacecraft" class="mission-svg">
  {lines}{craft}
  <text x="180" y="196" fill="{MUTED}" font-size="10" text-anchor="middle">spacing down to about 7 km, up to hundreds of km</text>
  <text x="180" y="210" fill="{MUTED}" font-size="10" text-anchor="middle">four points resolve gradients: currents, curl and divergence of B</text>
</svg>"""


def logo_svg(size: int = 64) -> str:
    """App mark: the four-spacecraft tetrahedron around a turbulent eddy.

    The same formation as the favicon, seen from above, with an Archimedean spiral
    centred on the inner spacecraft and drawn over the edges. Cobalt edges and nodes,
    the eddy in the light tint.
    """
    cobalt, page = "#3566d6", "#141415"
    top, left, right, inner = (32, 6), (7, 54), (57, 54), (32, 38)
    th = np.linspace(0, 2 * np.pi * 2.25, 200)
    r = 4.2 + 9.6 * th / th[-1]
    xs, ys = inner[0] + r * np.cos(th + 0.6), inner[1] + r * np.sin(th + 0.6)
    spiral = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in zip(xs, ys))
    edges = [(top, left), (left, right), (right, top), (inner, top), (inner, left), (inner, right)]
    lines = "".join(f'<line x1="{a[0]}" y1="{a[1]}" x2="{b[0]}" y2="{b[1]}"/>' for a, b in edges)
    outer = "".join(f'<circle cx="{x}" cy="{y}" r="5"/>' for x, y in (top, left, right))
    return (f'<svg viewBox="0 0 64 64" width="{size}" height="{size}" role="img" '
            f'aria-label="MMS Turbulence Lab" class="app-logo">'
            f'<g stroke="{cobalt}" stroke-width="2.2" stroke-linecap="round">{lines}</g>'
            f'<path d="{spiral}" fill="none" stroke="{page}" stroke-width="4.2" stroke-linecap="round"/>'
            f'<path d="{spiral}" fill="none" stroke="{ACCENT}" stroke-width="1.7" stroke-linecap="round"/>'
            f'<g fill="{cobalt}" stroke="{page}" stroke-width="2">{outer}'
            f'<circle cx="{inner[0]}" cy="{inner[1]}" r="3.6"/></g></svg>')
