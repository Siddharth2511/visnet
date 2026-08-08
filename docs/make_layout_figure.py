#!/usr/bin/env python3
"""Regenerate docs/layout_topdown.png — the purdue.sdf camera rig and the
default target trajectories, drawn from the same constants the sim uses.

Deps: numpy, matplotlib.  (docs/four_camera_views.png is captured from a live
sim_headless.launch.py run instead — see docs/README note in the main README.)
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# worlds/purdue.sdf camera models: x, y, z, yaw (optical axis horizontal)
RIG = {"camera_0": (10, 10, 10, -2.35), "camera_1": (-10, 10, 10, -0.78),
       "camera_2": (-10, -10, 10, 0.78), "camera_3": (10, -10, 10, 2.35)}

# sim_target_pose_pub.py defaults as passed by sim.launch.py
AMP_X, AMP_Y, RATE, PHASE, ALT, VAMP = 1.8, 1.2, 0.45, 0.6, 1.4, 0.2
BIRD_X_OFFSET = 3.0

th = np.linspace(0, 2 * np.pi / RATE, 600) * RATE
x = AMP_X * np.sin(th)
y = AMP_Y * np.sin(2 * th + PHASE)

fig, ax = plt.subplots(figsize=(7.2, 6.2), dpi=150)
ax.plot(x, y, lw=1.4, color="#c23b22", label="drone1 figure-8 (period 14 s, z = 1.2–1.6 m)")
ax.plot(x + BIRD_X_OFFSET, y, lw=1.4, color="#2d6cb5", ls="--",
        label="bird1 — same path, +3 m in x")

for name, (cx, cy, cz, yaw) in RIG.items():
    ax.plot(cx, cy, "s", ms=10, color="#444")
    n = np.array([np.cos(yaw), np.sin(yaw)])
    ax.annotate("", xy=(cx + 3.2 * n[0], cy + 3.2 * n[1]), xytext=(cx, cy),
                arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.8))
    off = (8, 8) if cy > 0 else (8, -18)
    ax.annotate(f"{name}\n({cx}, {cy}, {cz}) m, yaw {yaw}", (cx, cy),
                textcoords="offset points", xytext=off, fontsize=8.5)

ax.plot(0, 0, "+", ms=12, mew=2, color="#888")
ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
ax.set_title("purdue.sdf rig, top-down: four cameras on a 10 m square at 10 m height,\n"
             "optical axes horizontal (arrows = boresight); default target trajectories",
             fontsize=10)
ax.set_aspect("equal"); ax.grid(alpha=0.3)
ax.set_xlim(-13.5, 15.5); ax.set_ylim(-13.5, 13.5)
ax.legend(loc="lower center", fontsize=8.5)
fig.tight_layout()
out = Path(__file__).resolve().parent / "layout_topdown.png"
fig.savefig(out)
print("saved", out)
