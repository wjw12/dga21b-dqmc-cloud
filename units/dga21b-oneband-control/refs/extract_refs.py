"""Read the published reference points from the vector paths of two open arXiv PDFs.

Varney et al., PRB 80, 075116 (2009), arXiv:0903.2519, Fig. 4 (p. 4): local moment C(0,0) = <m^2>
on a 10 x 10 lattice against U at beta t = 4, 12, 24.
Sengupta, Scalettar and Singh, PRB 66, 144420 (2002), arXiv:cond-mat/0205107, Fig. 3 (p. 3):
single-mode-approximation magnon energy w(q)/w(0, pi) along the magnetic zone boundary, 8 x 8, beta t = 3.

Markers are vector paths, so marker centres are exact; the axis is calibrated on the tick labels
(Varney) or on the normalisation point w(0, pi)/w(0, pi) = 1 and the tick-label spacing (Sengupta).
Fetch the PDFs first with `tools/lit/lit fulltext arXiv:0903.2519` and `... arXiv:cond-mat/0205107`.
usage: python -I extract_refs.py  (prints JSON)
"""
import glob
import json
import os

import pymupdf

CACHE = os.path.expanduser("~/.cache/lit/pdf")


def pdf(stem):
    return pymupdf.open(sorted(glob.glob(os.path.join(CACHE, stem + "*.pdf")))[0])


def varney_fig4():
    page = pdf("10.1103_physrevb.80.075116")[3]
    clip = pymupdf.Rect(62, 52, 288, 221)
    colours = {(0.0, 0.0, 1.0): 24, (1.0, 0.0, 0.0): 12, (0.0, 0.0, 0.0): 4}
    frame = [d["rect"] for d in page.get_drawings() if d["rect"].intersects(clip) and d["rect"].width > 175][0]
    x0, x1, y_top, y_bot = frame.x0, frame.x1, frame.y0, frame.y1  # U = 0..16, C = 1.0..0.5
    out = {}
    for d in page.get_drawings():
        r = d["rect"]
        if not r.intersects(clip) or d["type"] != "s" or abs(r.width - 3.9) > 0.2:
            continue
        beta = colours[tuple(round(c, 2) for c in d["color"])]
        u = (0.5 * (r.x0 + r.x1) - x0) / (x1 - x0) * 16
        c = 0.5 + (y_bot - 0.5 * (r.y0 + r.y1)) / (y_bot - y_top) * 0.5
        if abs(u - round(u)) < 0.02 and u > 0.5 and c > 0.52:  # data markers, not the legend
            out[f"beta{beta}_U{round(u)}"] = round(c, 4)
    return out


def sengupta_fig3():
    page = pdf("10.1103_physrevb.66.144420")[2]
    clip = pymupdf.Rect(330, 40, 600, 230)
    words = {w[4]: 0.5 * (w[1] + w[3]) for w in page.get_text("words", clip=clip)}
    per_tenth = 0.5 * (words["0.8"] - words["1.0"])  # points per 0.1 in w/w(0,pi)
    lines = [d for d in page.get_drawings() if d["rect"].intersects(clip) and d["rect"].width > 200
             and len(d["items"]) == 4 and all(i[0] == "l" for i in d["items"])]
    labels = ["U2", "U4", "U6", "U8", "Heisenberg_J0.4"]  # polyline order = legend order
    qs = ["(0,pi)", "(pi/4,3pi/4)", "(pi/2,pi/2)", "(3pi/4,pi/4)", "(pi,0)"]
    out = {}
    for lab, d in zip(labels, lines):
        ys = [d["items"][0][1].y] + [it[2].y for it in d["items"]]
        out[lab] = {q: round(1 - (y - ys[0]) / per_tenth * 0.1, 4) for q, y in zip(qs, ys)}
    return out


if __name__ == "__main__":
    print(json.dumps({"varney2009_fig4_C00_10x10": varney_fig4(),
                      "sengupta2002_fig3_w_over_w0pi_8x8_beta3": sengupta_fig3()}, indent=1))
