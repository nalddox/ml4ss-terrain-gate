"""Loader for the cached per-view evidence features (the input contract of the fusion stage).

Layout, same as ECE 532 A2 plus a mask and per-row context:
  <cache_dir>/features.npz
      {split}_x{m}      float32 [N, d_m]   frozen features of view m (camera, lidar, map)
      {split}_mask      bool    [N, M]     view available (camera dropped, LiDAR too sparse, ...)
      {split}_y         int64   [N]        class index (0 traversable, 1 hazard = GND stairs-or-curb)
      {split}_edge      int64   [N]        edge id
      {split}_range_m   float32 [N]        distance from robot to edge when the frame was taken
      {split}_location  int64   [N]        location id used for the by-location split
      {split}_map_age_y float32 [N]        age of the edge's map label in years (drives the map discount)
      {split}_osm_tier  int64   [N]        risk tier from OSM context before arrival (0 T0, 1 T1, 2 T2)
      {split}_frame     int64   [N]        2 Hz frame index k (data/gnd/frames/<k>.jpg)
      {split}_t         float64 [N]        camera timestamp of the frame (Unix s)
      {split}_bearing_deg float32 [N]      bearing of the edge's closest point from the robot heading
      {split}_hazard_kind int64 [N]        0 none, 1 curb, 2 stairs (reporting only; the class is binary)
      {split}_cam_projected bool [N]       camera feature pooled at the projected edge point (else CLS)
  Rows are sorted by edge, then by decreasing range (the approach order the gate consumes).
  <cache_dir>/c1_points.npz
      {split}_points  float16 [total, 3]  raw LiDAR strip around the edge for checker C1, all rows concatenated
      {split}_offsets int64   [N+1]       row i's points are points[offsets[i]:offsets[i+1]]
  <cache_dir>/metadata.json
      {"views": [...], "input_dims": [...], "classes": [...], "splits": [...]}

The cache is built from the GND bags by src.build_cache (one-time). Splits are by location.
"""
from pathlib import Path
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CONTEXT_KEYS = ('edge', 'range_m', 'location', 'map_age_y', 'osm_tier', 'frame', 't', 'bearing_deg', 'hazard_kind',
                'cam_projected')


def load_metadata(cache_dir):
    return json.loads((ROOT / cache_dir / 'metadata.json').read_text())


def load_split(split, cache_dir, limit=None, device='cpu'):
    """Return (features [M x [N,d_m]], mask [N,M] bool, labels [N], context dict, metadata)."""
    metadata = load_metadata(cache_dir)
    if split not in metadata['splits']:
        raise ValueError(f'Unknown split {split!r}; cache has {metadata["splits"]}')
    with np.load(ROOT / cache_dir / 'features.npz', allow_pickle=False) as data:
        x = [torch.tensor(data[f'{split}_x{m}'][:limit], device=device) for m in range(len(metadata['views']))]
        mask = torch.tensor(data[f'{split}_mask'][:limit], dtype=torch.bool, device=device)
        y = torch.tensor(data[f'{split}_y'][:limit], dtype=torch.long, device=device)
        context = {k: data[f'{split}_{k}'][:limit] for k in CONTEXT_KEYS if f'{split}_{k}' in data}
    if [t.shape[1] for t in x] != list(metadata['input_dims']):
        raise ValueError('Feature widths do not match metadata input_dims')
    return x, mask, y, context, metadata


def c1_crops(cache_dir, split):
    """List of float16 [n_i, 3] C1 crops for a split, in cache row order."""
    with np.load(ROOT / cache_dir / 'c1_points.npz', allow_pickle=False) as c:
        pts, off = c[f'{split}_points'], c[f'{split}_offsets']
    return [pts[off[i]:off[i + 1]] for i in range(len(off) - 1)]
