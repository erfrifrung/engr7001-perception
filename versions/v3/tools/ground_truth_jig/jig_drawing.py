"""BS 8888-style dimensioned workshop drawing of the stop jig (A3 landscape, plan at 1:2).

One list of drawing primitives in sheet millimetres (origin bottom-left, y up) is rendered twice:
to SVG (hand-written, no dependencies) and to PDF (reportlab).  First-angle projection: the front
elevation is drawn above the plan.  Feature positions use tabular coordinate dimensioning from the
datum system A (underside) | B (Y-fence face, x = 0) | C (X-fence face, y = 0).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

A3_W, A3_H = 420.0, 297.0
DRAWING_NO = "WP3-GTJ-001"
REV = "A"
DRAW_DATE = date(2026, 12, 3).isoformat()


@dataclass
class Sheet:
    w: float = A3_W
    h: float = A3_H
    ops: list = field(default_factory=list)

    def line(self, x0, y0, x1, y1, lw=0.25, dash=None):
        self.ops.append(("line", (x0, y0, x1, y1), lw, dash))

    def poly(self, pts, lw=0.35, dash=None, closed=True, fill=None):
        self.ops.append(("poly", [tuple(p) for p in pts], lw, dash, closed, fill))

    def circle(self, x, y, r, lw=0.25, dash=None):
        self.ops.append(("circle", (x, y, r), lw, dash))

    def text(self, x, y, s, size=2.5, anchor="l", bold=False, rot=0.0, mono=False):
        self.ops.append(("text", (x, y), s, size, anchor, bold, rot, mono))

    def arrow(self, x, y, ang, size=2.5):
        a1, a2 = ang + math.radians(160), ang - math.radians(160)
        self.poly([(x, y), (x + size * math.cos(a1), y + size * math.sin(a1)),
                   (x + size * math.cos(a2), y + size * math.sin(a2))], lw=0.1, fill=True)

    # ---- dimensions ------------------------------------------------------------------------------
    def dim_h(self, xa, xb, yf, yd, label=None, ya=None):
        ya = yf if ya is None else ya
        for x, y0 in ((xa, ya), (xb, yf)):
            s = 1 if yd > y0 else -1
            self.line(x, y0 + s * 1.0, x, yd + s * 1.5, 0.18)
        self.line(xa, yd, xb, yd, 0.18)
        self.arrow(xa, yd, math.pi)
        self.arrow(xb, yd, 0.0)
        self.text((xa + xb) / 2, yd + 0.8, label, 2.5, "c")

    def dim_v(self, ya, yb, xf, xd, label=None, xa=None):
        xa = xf if xa is None else xa
        for y, x0 in ((ya, xa), (yb, xf)):
            s = 1 if xd > x0 else -1
            self.line(x0 + s * 1.0, y, xd + s * 1.5, y, 0.18)
        self.line(xd, ya, xd, yb, 0.18)
        self.arrow(xd, ya, -math.pi / 2)
        self.arrow(xd, yb, math.pi / 2)
        self.text(xd - 0.8, (ya + yb) / 2, label, 2.5, "c", rot=90)

    # ---- backends --------------------------------------------------------------------------------
    def svg(self) -> str:
        H = self.h

        def P(x, y):
            return f"{x:.3f},{H - y:.3f}"

        def stroke(lw, dash):
            d = f' stroke-dasharray="{" ".join(f"{v:g}" for v in dash)}"' if dash else ""
            return f'stroke="#000" stroke-width="{lw:g}"{d}'

        out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w:g}mm" height="{self.h:g}mm" '
               f'viewBox="0 0 {self.w:g} {self.h:g}">',
               f'<title>{DRAWING_NO} rev {REV} ground-truth stop jig</title>',
               f'<rect x="0" y="0" width="{self.w:g}" height="{self.h:g}" fill="#fff"/>']
        for op in self.ops:
            k = op[0]
            if k == "line":
                (x0, y0, x1, y1), lw, dash = op[1:]
                out.append(f'<line x1="{x0:.3f}" y1="{H - y0:.3f}" x2="{x1:.3f}" y2="{H - y1:.3f}" '
                           f'{stroke(lw, dash)} fill="none"/>')
            elif k == "poly":
                pts, lw, dash, closed, fill = op[1:]
                tag = "polygon" if closed else "polyline"
                f = 'fill="#000"' if fill else 'fill="none"'
                out.append(f'<{tag} points="{" ".join(P(*p) for p in pts)}" {stroke(lw, dash)} {f}/>')
            elif k == "circle":
                (x, y, r), lw, dash = op[1:]
                out.append(f'<circle cx="{x:.3f}" cy="{H - y:.3f}" r="{r:.3f}" {stroke(lw, dash)} fill="none"/>')
            elif k == "text":
                (x, y), s, size, anchor, bold, rot, mono = op[1:]
                a = {"l": "start", "c": "middle", "r": "end"}[anchor]
                fam = "Courier New, monospace" if mono else "Arial, Helvetica, sans-serif"
                tr = f' transform="rotate({-rot:g} {x:.3f} {H - y:.3f})"' if rot else ""
                weight = ' font-weight="bold"' if bold else ""
                s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                out.append(f'<text x="{x:.3f}" y="{H - y:.3f}" font-size="{size * 1.35:.2f}" font-family="{fam}" '
                           f'text-anchor="{a}"{weight}{tr} '
                           f'xml:space="preserve">{s}</text>')
        out.append("</svg>")
        return "\n".join(out) + "\n"

    def pdf(self, path: Path) -> None:
        from reportlab.lib.units import mm
        from reportlab.pdfgen import canvas

        c = canvas.Canvas(str(path), pagesize=(self.w * mm, self.h * mm), invariant=1)
        c.setTitle(f"{DRAWING_NO} rev {REV} ground-truth stop jig")
        c.setViewerPreference("PrintScaling", "None")
        for op in self.ops:
            k = op[0]
            if k in ("line", "poly", "circle"):
                lw, dash = op[2], op[3]
                c.setLineWidth(lw * mm)
                c.setDash([d * mm for d in dash] if dash else [])
            if k == "line":
                x0, y0, x1, y1 = op[1]
                c.line(x0 * mm, y0 * mm, x1 * mm, y1 * mm)
            elif k == "poly":
                pts, closed, fill = op[1], op[4], op[5]
                p = c.beginPath()
                p.moveTo(pts[0][0] * mm, pts[0][1] * mm)
                for x, y in pts[1:]:
                    p.lineTo(x * mm, y * mm)
                if closed:
                    p.close()
                c.drawPath(p, stroke=1, fill=1 if fill else 0)
            elif k == "circle":
                x, y, r = op[1]
                c.circle(x * mm, y * mm, r * mm, stroke=1, fill=0)
            elif k == "text":
                (x, y), s, size, anchor, bold, rot, mono = op[1:]
                font = ("Courier" if mono else "Helvetica") + ("-Bold" if bold else "")
                c.setFont(font, size * 1.35 * mm)
                c.saveState()
                c.translate(x * mm, y * mm)
                c.rotate(rot)
                {"l": c.drawString, "c": c.drawCentredString, "r": c.drawRightString}[anchor](0, 0, s)
                c.restoreState()
        c.setDash([])
        c.showPage()
        c.save()


def _datum_flag(sh: Sheet, x, y, letter, ang):
    """Datum feature symbol: filled triangle on the feature, leader, boxed letter."""
    dx, dy = math.cos(ang), math.sin(ang)
    sh.poly([(x - 1.5 * dy, y + 1.5 * dx), (x + 1.5 * dy, y - 1.5 * dx), (x + 2.6 * dx, y + 2.6 * dy)],
            lw=0.1, fill=True)
    bx, by = x + 8 * dx, y + 8 * dy
    sh.line(x + 2.6 * dx, y + 2.6 * dy, bx, by, 0.25)
    sh.poly([(bx - 2.5, by - 2.5 + 2.5 * dy), (bx + 2.5, by - 2.5 + 2.5 * dy), (bx + 2.5, by + 2.5 + 2.5 * dy),
             (bx - 2.5, by + 2.5 + 2.5 * dy)], lw=0.3)
    sh.text(bx, by - 1.1 + 2.5 * dy, letter, 3.2, "c", bold=True)


def _first_angle_symbol(sh: Sheet, x, y):
    # truncated cone: front view (trapezoid) on the left... first angle puts the end view (circles) on the RIGHT
    sh.poly([(x, y + 1.5), (x + 9, y), (x + 9, y + 8), (x, y + 6.5)], lw=0.3)
    sh.line(x - 1, y + 4, x + 10, y + 4, 0.15, (2, 0.6, 0.4, 0.6))
    sh.circle(x + 16, y + 4, 4, 0.3)
    sh.circle(x + 16, y + 4, 2.25, 0.3)
    sh.line(x + 11, y + 4, x + 21, y + 4, 0.15, (2, 0.6, 0.4, 0.6))


def build_sheet(lay, frame: str) -> Sheet:
    from generate_ground_truth_jig import regular_poly  # noqa: PLC0415

    p = lay.params
    sh = Sheet()
    S = 0.5  # plan scale 1:2
    x0, y0, x1, y1 = lay.plate
    # border and zones
    sh.poly([(10, 10), (A3_W - 10, 10), (A3_W - 10, A3_H - 10), (10, A3_H - 10)], lw=0.7)
    ox, oy = 45.0 - x0 * S, 32.0 - y0 * S          # sheet position of the jig origin in plan
    top_y = oy + y1 * S

    def J(x, y):
        return ox + x * S, oy + y * S

    # ---------------- plan view (1:2)
    sh.poly([J(x0, y0), J(x1, y0), J(x1, y1), J(x0, y1)], lw=0.5)
    for f in lay.fences:
        sh.poly([J(*q) for q in f], lw=0.5)
    for pk in lay.pockets:
        sh.poly([J(*q) for q in pk.poly], lw=0.35)
        cx, cy = J(pk.cx, pk.cy)
        sh.line(cx - 1.5, cy, cx + 1.5, cy, 0.13)
        sh.line(cx, cy - 1.5, cx, cy + 1.5, 0.13)
        sh.text(cx, cy + 1.6, pk.station_key, 1.9, "c")
    for i, (dx, dy) in enumerate(lay.divots, 1):
        cx, cy = J(dx, dy)
        sh.poly([J(*q) for q in regular_poly(dx, dy, p.divot_r, p.divot_segments)], lw=0.3)
        sh.circle(cx, cy, 0.25, 0.2)
        sh.text(cx + 2.4, cy + 1.2, f"D{i}", 2.2, bold=True)
    # centre lines through origin (datum intersection)
    ax, ay = J(0, 0)
    sh.line(ax - 4, ay, ax + 12, ay, 0.15, (4, 1, 1, 1))
    sh.line(ax, ay - 4, ax, ay + 12, 0.15, (4, 1, 1, 1))
    sh.text(ax + 1.2, ay + 1.0, "0,0", 2.0, bold=True)
    # datums
    _datum_flag(sh, *J(-p.fence_w / 2 + p.fence_w / 2, (y1 - p.divot_strip) * 0.55), "B", 0.0)
    _datum_flag(sh, *J((x1 - p.divot_strip) * 0.55, 0.0), "C", math.pi / 2)
    # overall dims
    sh.dim_h(*J(x0, 0)[0:1], J(x1, 0)[0], oy + y0 * S, oy + y0 * S - 9, f"{x1 - x0:.1f}")
    sh.dim_v(oy + y0 * S, top_y, ox + x0 * S, ox + x0 * S - 9, f"{y1 - y0:.1f}")
    sh.dim_h(J(x0, 0)[0], J(0, 0)[0], oy + y0 * S, oy + y0 * S - 4.5, f"{-x0:.1f}")
    sh.dim_v(oy + y0 * S, J(0, 0)[1], ox + x0 * S, ox + x0 * S - 4.5, f"{-y0:.1f}")
    sh.dim_h(J(-p.fence_w, 0)[0], J(0, 0)[0], top_y, top_y + 5, f"{p.fence_w:g}", ya=J(0, y1 - p.divot_strip)[1])
    sh.dim_h(J(0, 0)[0], J(p.corner_relief, 0)[0], oy + y0 * S, oy + y0 * S - 4.5, "")
    sh.text(J(p.corner_relief, 0)[0] + 1, oy + y0 * S - 4.0, f"{p.corner_relief:g} relief", 2.0)
    sh.text((J(x0, 0)[0] + J(x1, 0)[0]) / 2, oy + y0 * S - 17, "PLAN  (SCALE 1:2)", 3.5, "c", bold=True)

    # ---------------- front elevation (first angle: above the plan), 1:2
    ey = top_y + 22
    T, FH = p.plate_t, p.fence_h
    sh.poly([(J(x0, 0)[0], ey), (J(x1, 0)[0], ey), (J(x1, 0)[0], ey + T * S), (J(x0, 0)[0], ey + T * S)], lw=0.5)
    sh.poly([(J(-p.fence_w, 0)[0], ey + T * S), (J(0, 0)[0], ey + T * S), (J(0, 0)[0], ey + (T + FH) * S),
             (J(-p.fence_w, 0)[0], ey + (T + FH) * S)], lw=0.5)
    sh.poly([(J(p.corner_relief, 0)[0], ey + T * S), (J(lay.fences[0][1][0], 0)[0], ey + T * S),
             (J(lay.fences[0][1][0], 0)[0], ey + (T + FH) * S), (J(p.corner_relief, 0)[0], ey + (T + FH) * S)],
            lw=0.5)
    for pk in lay.pockets:  # hidden pocket floors
        xa, _, xb, _ = (min(q[0] for q in pk.poly), 0, max(q[0] for q in pk.poly), 0)
        sh.line(J(xa, 0)[0], ey + (T - p.pocket_depth) * S, J(xb, 0)[0], ey + (T - p.pocket_depth) * S, 0.18,
                (1.5, 0.8))
    sh.dim_v(ey, ey + T * S, J(x1, 0)[0], J(x1, 0)[0] + 6, f"{T:g}")
    sh.dim_v(ey + T * S, ey + (T + FH) * S, J(-p.fence_w, 0)[0], J(x0, 0)[0] - 5, f"{FH:g}")
    _datum_flag(sh, (J(x0, 0)[0] + J(x1, 0)[0]) / 2, ey, "A", -math.pi / 2)
    sh.text((J(x0, 0)[0] + J(x1, 0)[0]) / 2 + 20, ey + (T + FH) * S + 3, "FRONT ELEVATION  (SCALE 1:2)", 3.5, "c",
            bold=True)

    # ---------------- detail: section through a pocket and a divot, 2:1
    dx0, dy0, D = 228.0, 214.0, 2.0
    w = 46.0
    sh.text(dx0 + w / 2, dy0 + (T + 2) * D + 7, "DETAIL X: TYPICAL SECTION (SCALE 2:1)", 3.0, "c", bold=True)
    pa, pb = dx0 + 6, dx0 + 20
    da = dx0 + 32
    prof = [(dx0, dy0), (dx0 + w, dy0), (dx0 + w, dy0 + T * D), (da + p.divot_r * D, dy0 + T * D),
            (da, dy0 + (T - p.divot_r) * D), (da - p.divot_r * D, dy0 + T * D), (pb, dy0 + T * D),
            (pb, dy0 + (T - p.pocket_depth) * D), (pa, dy0 + (T - p.pocket_depth) * D), (pa, dy0 + T * D),
            (dx0, dy0 + T * D)]
    sh.poly(prof, lw=0.5)
    for k in range(int(w / 2.5)):  # hatching (45 deg) clipped by eye to the slab below the pocket floor
        hx = dx0 + 1.5 + k * 2.5
        sh.line(hx, dy0 + 0.6, min(hx + (T - p.pocket_depth) * D - 1.2, dx0 + w - 0.6),
                dy0 + 0.6 + min((T - p.pocket_depth) * D - 1.2, dx0 + w - 0.6 - hx), 0.13)
    sh.dim_v(dy0 + (T - p.pocket_depth) * D, dy0 + T * D, pa, pa - 4, f"{p.pocket_depth:g}")
    sh.dim_v(dy0, dy0 + T * D, dx0 + w, dx0 + w + 5, f"{T:g}")
    sh.dim_h(da - p.divot_r * D, da + p.divot_r * D, dy0 + T * D, dy0 + T * D + 6, f"Ø{2 * p.divot_r:g}")
    sh.text(da - 4, dy0 - 8, "divot: 90\u00b0 cone, depth 3 (TCP touch-off)", 2.0)
    sh.text(dx0, dy0 - 4, "pocket = block + 2 x clearance", 2.0)

    # ---------------- feature table
    tx, ty = 228.0, 196.0
    sh.text(tx, ty, "FEATURE TABLE  (coordinates of centre from datums B | C; depth from top face)", 2.6, bold=True)
    hdr = f"{'ID':<9}{'X':>8}{'Y':>8}{'ANG':>6}{'L x W (+0.10/0)':>17}{'DEPTH':>7}"
    sh.text(tx, ty - 4.5, hdr, 2.2, mono=True, bold=True)
    rows = [(pk.station_key, pk.cx, pk.cy, pk.yaw_deg, f"{pk.block.L + 2 * p.clearance:.2f} x "
             f"{pk.block.W + 2 * p.clearance:.2f}", f"{p.pocket_depth:.1f}") for pk in lay.pockets]
    rows += [(f"D{i}", x, y, 0.0, f"Ø{2 * p.divot_r:.2f} 90° cone", f"{p.divot_r:.1f}")
             for i, (x, y) in enumerate(lay.divots, 1)]
    for i, (sid, x, y, a, size, dep) in enumerate(rows):
        sh.text(tx, ty - 8.6 - 3.3 * i, f"{sid:<9}{x:8.2f}{y:8.2f}{a:6.1f}{size:>17}{dep:>7}", 2.2, mono=True)
    ny = ty - 8.6 - 3.3 * len(rows) - 3
    notes = [
        "NOTES",
        "1. Dimensions in mm. Do not scale. Interpret per BS 8888 / ISO 8015 (independency).",
        "2. General tolerances ISO 2768-mK unless stated.",
        f"3. Pocket centre position: ±0.05 (CNC) / ±0.20 (FDM) relative to A | B | C.",
        f"4. Pocket size = block + 2 x {p.clearance:.2f} clearance, tol +0.10/0. Yaw ±0.1°.",
        "5. Internal pocket corners: dog-bone or Ø3 relief so square blocks seat fully.",
        "6. Datum faces B and C: flatness 0.05, perpendicular to A within 0.05.",
        f"7. Frame origin = intersection of B and C at the top face. Source: {frame}.",
        "8. Material: 6082-T6 Al, acetal or MDF (CNC); PLA/PETG 100% walls (FDM).",
    ]
    for i, s in enumerate(notes):
        sh.text(tx, ny - 3.4 * i, s, 2.2, bold=(i == 0))

    # ---------------- title block (bottom right)
    bx0, by0, bx1, by1 = 250.0, 10.0, A3_W - 10, 46.0
    sh.poly([(bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1)], lw=0.5)
    for yy in (19.0, 28.0, 37.0):
        sh.line(bx0, yy, bx1, yy, 0.25)
    sh.line(330.0, by0, 330.0, by1, 0.25)
    sh.text(bx0 + 2, 39.5, "TITLE: WP3 GROUND-TRUTH STOP JIG", 2.6, bold=True)
    sh.text(bx0 + 2, 30.5, f"DRAWING No: {DRAWING_NO}   REV {REV}", 2.5)
    sh.text(bx0 + 2, 21.5, f"SCALE 1:2 (DETAIL 2:1) ON A3   UNITS mm", 2.5)
    sh.text(bx0 + 2, 12.5, f"DATE {DRAW_DATE}   SHEET 1/1", 2.5)
    sh.text(332, 39.5, "75x25x15 BLOCK + 45 CUBE", 2.4, bold=True)
    sh.text(332, 30.5, "DRAWN: generate_ground_truth_jig.py", 2.2)
    sh.text(332, 21.5, "PROJECTION: FIRST ANGLE", 2.2)
    _first_angle_symbol(sh, 380, 11.0)
    return sh


def write_drawing(stem: Path, lay, frame: str) -> Sheet:
    sh = build_sheet(lay, frame)
    Path(f"{stem}.svg").write_text(sh.svg())
    sh.pdf(Path(f"{stem}.pdf"))
    return sh
