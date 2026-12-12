"""Print vid2sim start/goal poses in the NavBench-GS world frame (no Isaac Sim needed).

    python NavbenchGS/scripts/inspect_scenario.py --data-root data/NavBenchGS            # all scenes
    python NavbenchGS/scripts/inspect_scenario.py --data-root data/NavBenchGS 0 3 \\
        --preview out/                                                                 # + PNG per scene

The preview shows a top-down view of the Gaussians with the start->goal line and a
point-splat view from the start pose (1 m above the road) looking at the goal.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from navbench_gs.scenarios.vid2sim import POSITIONS_JSON, load_scenario


def _first_person(pts, rgb, eye, target, w=480, h=270, f=200.0):
    fwd = np.r_[target[:2] - eye[:2], 0.0]
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    down = np.cross(fwd, right)
    d = pts - eye
    xc, yc, zc = d @ right, d @ down, d @ fwd
    m = zc > 0.3
    u = (f * xc[m] / zc[m] + w / 2).astype(int)
    v = (f * yc[m] / zc[m] + h / 2).astype(int)
    ok = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    u, v, z, c = u[ok], v[ok], zc[m][ok], rgb[m][ok]
    img = np.ones((h, w, 3))
    order = np.argsort(-z)  # far to near
    for du in (0, 1):
        for dv in (0, 1):
            img[v[order] + dv, u[order] + du] = c[order]
    return img


def save_preview(data_root, sc, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from navbench_gs.scenarios.vid2sim import scene_to_world

    d = sc.gaussians_dir
    pos = torch.load(os.path.join(d, "position.pt"), map_location="cpu").float().numpy().reshape(-1, 3)
    rgb = torch.load(os.path.join(d, "color.pt"), map_location="cpu").float().numpy().reshape(-1, 3)
    opa = torch.load(os.path.join(d, "opacity.pt"), map_location="cpu").float().numpy().reshape(-1)
    if opa.min() < 0.0 or opa.max() > 1.0:
        opa = 1.0 / (1.0 + np.exp(-opa))
    keep = opa > 0.3
    pts, rgb = scene_to_world(pos[keep]), np.clip(rgb[keep], 0.0, 1.0)

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.6]})
    i = np.random.default_rng(0).choice(len(pts), min(len(pts), 400_000), replace=False)
    i = i[np.argsort(-pts[i, 2])]  # draw high first so the road ends up on top
    a0.scatter(pts[i, 0], pts[i, 1], c=rgb[i], s=0.1, rasterized=True)
    a0.annotate("", xy=sc.goal[:2], xytext=sc.start[:2],
                arrowprops=dict(color="red", lw=3, arrowstyle="->"))
    a0.plot(*sc.start[:2], "ro")
    lo = np.minimum(sc.start[:2], sc.goal[:2]) - 15
    hi = np.maximum(sc.start[:2], sc.goal[:2]) + 15
    a0.set_xlim(lo[0], hi[0]); a0.set_ylim(lo[1], hi[1]); a0.set_aspect("equal")
    a0.set_xlabel("world x (m)"); a0.set_ylabel("world y (m)")
    a0.set_title(f"scene {sc.scene_id}: top-down, start->goal")
    a1.imshow(_first_person(pts, rgb, sc.start + [0.0, 0.0, 1.0], sc.goal))
    a1.axis("off"); a1.set_title("view from start (1 m above road) towards goal")
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"scenario_{sc.scene_id}.png")
    plt.savefig(path, dpi=80); plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene_ids", nargs="*", help="Scene ids (default: all in the JSON).")
    ap.add_argument("--data-root", default="data/NavBenchGS")
    ap.add_argument("--preview", metavar="DIR", default=None, help="Write a preview PNG per scene.")
    args = ap.parse_args()

    ids = args.scene_ids
    if not ids:
        with open(os.path.join(args.data_root, POSITIONS_JSON)) as f:
            ids = sorted(json.load(f), key=int)

    print(f"{'scene':>5} {'start (x, y, z)':>24} {'goal (x, y, z)':>24} {'yaw':>6} {'slope':>7}")
    for sid in ids:
        sc = load_scenario(args.data_root, sid)
        fmt = lambda p: f"({p[0]:6.1f}, {p[1]:6.1f}, {p[2]:5.2f})"
        line = f"{sc.scene_id:>5} {fmt(sc.start):>24} {fmt(sc.goal):>24} {np.degrees(sc.yaw):5.0f}° {np.degrees(sc.slope):6.1f}°"
        if args.preview:
            line += f"  -> {save_preview(args.data_root, sc, args.preview)}"
        print(line)


if __name__ == "__main__":
    main()
