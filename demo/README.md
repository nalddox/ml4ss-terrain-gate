# Presentation demo

Open `demo/index.html` in a browser (works offline; double-click or `xdg-open demo/index.html`).
It steps a robot's approach to one route edge frame by frame: camera frame, position on the map,
per-view and fused opinions, the gate's obligations, C1's LiDAR height profile, and the decisions of
TMC, calibrated TMC and the proposed gate.

Keys: ← → step, space play, Home/End, 1–4 scene, c cycle condition.

Regenerate the data (about 35 s on CPU; retrains seed 0 on the fold that holds the edges and asserts
every decision matches `experiments/cpu/decisions_*.json`):

    python -m analysis.demo_trace --edges 720 858 431 --control 204

Writes `demo/trace.js` and copies the edges' camera frames to `demo/img/`.
