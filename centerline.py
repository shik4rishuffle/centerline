#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "numpy>=2.0",
#     "pillow>=10.0",
#     "scikit-image>=0.24",
# ]
# ///
#!/usr/bin/env python3
"""
Centerline vectoriser for thin single-weight line drawings.

potrace/vtracer trace the OUTLINE of a stroke, so every line becomes a closed
loop of two parallel edges. For a continuous-line drawing you usually want the
CENTERLINE: one open path per stroke, with an SVG stroke-width you can change.

  python3 centerline.py in.png out.svg [--threshold 170] [--stroke 2.2]
"""
import argparse, sys
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize, remove_small_objects

NBRS = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]


def load_mask(path, threshold, invert):
    im = Image.open(path).convert("L")
    a = np.array(im)
    mask = a < threshold if not invert else a > threshold
    return mask


def trace_skeleton(skel, min_len):
    """Walk the 1px skeleton into a list of polylines."""
    H, W = skel.shape
    pad = np.zeros((H + 2, W + 2), bool)
    pad[1:-1, 1:-1] = skel
    pts = {(y, x) for y, x in zip(*np.nonzero(pad))}

    def nbrs(p):
        y, x = p
        return [(y + dy, x + dx) for dy, dx in NBRS if (y + dy, x + dx) in pts]

    deg = {p: len(nbrs(p)) for p in pts}
    used = set()          # edges already walked, as frozenset pairs
    paths = []

    def walk(start, first):
        path = [start, first]
        used.add(frozenset((start, first)))
        cur, prev = first, start
        while True:
            if deg[cur] != 2:          # endpoint or junction -> stop
                break
            nxt = [n for n in nbrs(cur)
                   if n != prev and frozenset((cur, n)) not in used]
            if not nxt:
                break
            n = nxt[0]
            used.add(frozenset((cur, n)))
            path.append(n)
            prev, cur = cur, n
        return path

    # endpoints and junctions first, so open strokes come out whole
    seeds = [p for p in pts if deg[p] != 2]
    for s in seeds:
        for n in nbrs(s):
            if frozenset((s, n)) not in used:
                paths.append(walk(s, n))
    # remaining closed loops
    for p in pts:
        for n in nbrs(p):
            if frozenset((p, n)) not in used:
                paths.append(walk(p, n))

    return [p for p in paths if len(p) >= min_len]


def rdp(points, eps):
    """Ramer-Douglas-Peucker simplification (iterative, NumPy 2.x safe)."""
    if len(points) < 3:
        return list(points)
    P = np.asarray(points, dtype=float)
    keep = np.zeros(len(P), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(P) - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = P[i], P[j]
        ab = b - a
        n = float(np.hypot(*ab))
        seg = P[i + 1:j] - a
        if n == 0:
            d = np.hypot(seg[:, 0], seg[:, 1])
        else:
            # 2-D cross product: ab.x * seg.y - ab.y * seg.x
            d = np.abs(ab[0] * seg[:, 1] - ab[1] * seg[:, 0]) / n
        k = int(d.argmax())
        if d[k] > eps:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return [tuple(p) for p in P[keep]]

def to_bezier(pts, smooth):
    """Catmull-Rom through the points -> cubic bezier 'd' string."""
    if len(pts) < 2:
        return ""
    P = [pts[0]] + list(pts) + [pts[-1]]
    d = [f"M{pts[0][0]:.1f} {pts[0][1]:.1f}"]
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) * smooth, p1[1] + (p2[1] - p0[1]) * smooth)
        c2 = (p2[0] - (p3[0] - p1[0]) * smooth, p2[1] - (p3[1] - p1[1]) * smooth)
        d.append(f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} "
                 f"{p2[0]:.1f} {p2[1]:.1f}")
    return " ".join(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--threshold", type=int, default=170)
    ap.add_argument("--invert", action="store_true")
    ap.add_argument("--stroke", type=float, default=2.2)
    ap.add_argument("--colour", default="#522E40")
    ap.add_argument("--despeckle", type=int, default=12,
                    help="drop blobs smaller than N px")
    ap.add_argument("--min-len", type=int, default=8,
                    help="drop traced paths shorter than N px")
    ap.add_argument("--epsilon", type=float, default=0.9,
                    help="RDP tolerance in px; higher = fewer nodes")
    ap.add_argument("--smooth", type=float, default=0.16)
    args = ap.parse_args()

    mask = load_mask(args.src, args.threshold, args.invert)
    H, W = mask.shape
    mask = remove_small_objects(mask, max_size=args.despeckle - 1)
    skel = skeletonize(mask)
    print(f"  source {W}x{H}, ink {mask.mean()*100:.1f}%, "
          f"skeleton {skel.sum()} px", file=sys.stderr)

    paths = trace_skeleton(skel, args.min_len)
    print(f"  {len(paths)} raw paths", file=sys.stderr)

    ds, nodes = [], 0
    for p in paths:
        xy = [(x - 1, y - 1) for y, x in p]      # undo pad, (row,col)->(x,y)
        xy = rdp(xy, args.epsilon)
        if len(xy) < 2:
            continue
        nodes += len(xy)
        ds.append(to_bezier(xy, args.smooth))

    body = "\n".join(f'  <path d="{d}"/>' for d in ds if d)
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">\n'
        f'<g fill="none" stroke="{args.colour}" stroke-width="{args.stroke}" '
        f'stroke-linecap="round" stroke-linejoin="round">\n{body}\n</g>\n</svg>\n'
    )
    with open(args.dst, "w") as f:
        f.write(svg)
    print(f"  wrote {args.dst}: {len(ds)} paths, {nodes} nodes", file=sys.stderr)


if __name__ == "__main__":
    sys.setrecursionlimit(100000)
    main()
