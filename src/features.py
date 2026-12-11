"""Frozen per-(edge, frame) evidence features (layer 1; nothing here is trained).

camera  DINOv2 ViT-S/14 (timm 'vit_small_patch14_dinov2.lvd142m', frozen) on the undistorted 224x168 view.
        The edge's closest point is projected with a nominal extrinsic (camera looks along the robot's x
        axis, cam_height_m above flat ground; GND ships no camera-LiDAR extrinsic) and the patch tokens in a
        3x3 window around it are mean-pooled. Off-image points fall back to the CLS token (flag kept).
lidar   Scan returns within lidar_self_filter_m of the sensor (robot body, mount) are dropped first.
        Height histogram of the scan points inside the edge footprint (lidar_buffer_m around the edge),
        relative to the ground under the robot, plus spread, point count and a per-cell height-jump summary.
        This is a descriptor for the learned head; checker C1 (src/checkers.py) has its own independent code.
map     OSM tag one-hot + kerb flags (graph.MAP_TAGS). Age goes to context (map discount), not the feature.

Writes <cache_dir>/features.npz + metadata.json (contract in src/data.py) and <cache_dir>/c1_points.npz
(raw LiDAR strip within c1_buffer_m of the edge for C1, float16, at most c1_max_points per row, relative to the
edge's closest point, stored ragged: points [total,3] + offsets [N+1]), and <cache_dir>/edges.json (edge geometry,
block/location, label, tier: used for per-fold buffers in location CV and as the route graph).
"""
from __future__ import annotations

import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src import gnd_io, graph

VIEWS = ['camera', 'lidar', 'map']
HIST_EDGES = np.round(np.arange(-1.0, 1.0001, 0.1), 3)           # 20 bins, metres relative to ground
KIND = {'none': 0, 'curb': 1, 'stairs': 2}
# 'buffer' edges (within split_buffer_m of another split's block in the fixed split) are cached too: the fixed
# split ignores them, and location cross-validation (src/cv.py) recomputes buffers per fold.
SPLITS = ['train', 'cal', 'test', 'buffer']


def camera_tokens(paths, batch=32, threads=4):
    """[n, 12, 16, 384] patch grid and [n, 384] CLS for each frame image path (float16)."""
    import timm
    import torch
    from PIL import Image
    from scipy import ndimage
    torch.set_num_threads(threads)
    K, D, _, _ = gnd_io.camera_info()
    sx, sy, K_out = gnd_io.undistort_maps(K, D)
    model = timm.create_model('vit_small_patch14_dinov2.lvd142m', pretrained=True, img_size=(168, 224),
                              num_classes=0).eval()
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    grids = np.zeros((len(paths), 12, 16, 384), np.float16)
    cls = np.zeros((len(paths), 384), np.float16)
    for s in range(0, len(paths), batch):
        imgs = []
        for path in paths[s:s + batch]:
            raw = np.asarray(Image.open(path), np.float32) / 255
            und = np.stack([ndimage.map_coordinates(raw[..., c], [sy, sx], order=1, mode='constant')
                            for c in range(3)], -1)
            imgs.append(((und - mean) / std).transpose(2, 0, 1))
        with torch.no_grad():
            tok = model.forward_features(torch.tensor(np.stack(imgs)))
        cls[s:s + batch] = tok[:, 0].numpy()
        grids[s:s + batch] = tok[:, 1:].reshape(-1, 12, 16, 384).numpy()
    return grids, cls, K_out


def project(K_out, cam_height, rel_xy):
    """Robot-frame (x forward, y left) ground point -> undistorted pixel (u, v); None if behind."""
    X, Y = rel_xy
    if X < 0.3:
        return None
    return K_out[0, 0] * (-Y) / X + K_out[0, 2], K_out[1, 1] * cam_height / X + K_out[1, 2]


def camera_feature(grid, cls, uv, w=224, h=168, patch=14):
    if uv is None or not (0 <= uv[0] < w and 0 <= uv[1] < h):
        return cls.astype(np.float32), False
    j, i = int(uv[0] // patch), int(uv[1] // patch)
    win = grid[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].reshape(-1, grid.shape[-1])
    return win.astype(np.float32).mean(0), True


def lidar_descriptor(pts, ground_z, rng_m):
    """[n,3] footprint points (SLAM frame) -> fixed-length descriptor (len HIST_EDGES - 1 + 6)."""
    n = len(pts)
    if n == 0:
        return np.zeros(len(HIST_EDGES) - 1 + 6, np.float32)
    dz = pts[:, 2] - ground_z
    hist = np.histogram(np.clip(dz, -0.999, 0.999), bins=HIST_EDGES)[0] / n
    cells = np.floor(pts[:, :2] / 0.3).astype(np.int64)
    _, inv = np.unique(cells, axis=0, return_inverse=True)
    med = np.array([np.median(dz[inv == c]) for c in range(inv.max() + 1)])
    jump = float(np.ptp(med)) if len(med) > 1 else 0.0
    extra = [np.log1p(n), np.percentile(dz, 95) - np.percentile(dz, 5), np.median(dz), jump,
             float((np.abs(dz) > 0.1).mean()), rng_m / 12.0]
    return np.concatenate([hist, extra]).astype(np.float32)


def map_feature(edge):
    v = np.zeros(len(graph.MAP_TAGS), np.float32)
    v[graph.MAP_TAGS.index(edge['tag'])] = 1
    v[graph.MAP_TAGS.index('kerb_raised')] = edge['kerb_raised']
    v[graph.MAP_TAGS.index('kerb_lowered')] = edge['kerb_lowered']
    return v


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(cfg, work=gnd_io.WORK):
    f = cfg.get('feature_build', {})
    cam_h = f.get('cam_height_m', 0.3)
    buf = f.get('lidar_buffer_m', 1.0)
    c1_max = f.get('c1_max_points', 2048)
    c1_buf = f.get('c1_buffer_m', 0.6)
    self_r = f.get('lidar_self_filter_m', 1.0)
    cache = gnd_io.ROOT / cfg['data']['cache_dir']
    cache.mkdir(parents=True, exist_ok=True)
    timings = {}
    t0 = time.time()

    g = json.loads((work / 'graph.json').read_text())
    edges = {e['edge']: {**e, 'poly': np.array(e['poly'])} for e in g['edges']}
    fr_all = graph.read_sessions(cfg)
    frames = fr_all['rows']
    assoc = list(csv.DictReader(open(work / 'assoc.csv')))
    assoc = [a for a in assoc if edges[int(a['edge'])]['split'] in SPLITS]
    used = sorted({int(a['i']) for a in assoc})
    pos = {i: n for n, i in enumerate(used)}

    grids, cls, K_out = camera_tokens([fr_all['work'][i] / 'frames' / f'{int(frames[i]["k"]):05d}.jpg' for i in used],
                                      threads=cfg.get('threads', 4))
    timings['camera_s'] = time.time() - t0

    t1 = time.time()
    rows = {s: dict(x0=[], x1=[], x2=[], mask=[], y=[], edge=[], range_m=[], location=[], map_age_y=[],
                    osm_tier=[], frame=[], session=[], t=[], bearing_deg=[], hazard_kind=[], cam_projected=[], c1=[],
                    c1_n=[])
            for s in SPLITS}
    blocks = sorted({tuple(e['block']) for e in edges.values()})
    by_frame = {}
    for a in assoc:
        by_frame.setdefault(int(a['i']), []).append(a)
    for i in used:
        fr = frames[i]
        g_id, ses = int(fr_all['g'][i]), int(fr_all['session'][i])
        yaw = float(fr['yaw'])
        robot = np.array([float(fr['x']), float(fr['y'])])
        Rl = gnd_io.quat_to_matrix([float(fr[k]) for k in ('lqx', 'lqy', 'lqz', 'lqw')])
        tl = np.array([float(fr[k]) for k in ('lx', 'ly', 'lz')])
        scan = np.load(fr_all['work'][i] / 'scans' / f'{int(fr["k"]):05d}.npy')
        scan = scan[np.linalg.norm(scan[:, :2], axis=1) >= self_r]      # self-filter: robot body and mount returns
        scan = scan @ Rl.T + tl
        near = np.linalg.norm(scan[:, :2] - robot, axis=1) < 3.0
        ground_z = np.percentile(scan[near, 2], 10) if near.sum() > 20 else tl[2] - 0.5
        for a in by_frame[i]:
            e = edges[int(a['edge'])]
            c = np.array([float(a['cx']), float(a['cy'])])
            rel = c - robot
            cs, sn = np.cos(yaw), np.sin(yaw)
            uv = project(K_out, cam_h, (cs * rel[0] + sn * rel[1], -sn * rel[0] + cs * rel[1]))
            xc, projected = camera_feature(grids[pos[i]], cls[pos[i]], uv)
            lo, hi = e['poly'].min(0) - buf, e['poly'].max(0) + buf
            box = scan[((scan[:, :2] >= lo) & (scan[:, :2] <= hi)).all(1)]
            pts = box[graph.poly_dist(box[:, :2], e['poly'])[0] <= buf] if len(box) else box
            rng_m = float(a['range_m'])
            xl = lidar_descriptor(pts, ground_z, rng_m)
            strip = pts[graph.poly_dist(pts[:, :2], e['poly'])[0] <= c1_buf] if len(pts) else pts
            rng = np.random.default_rng((cfg['seed'], g_id, int(e['edge'])))   # order-independent subsample
            crop = strip if len(strip) <= c1_max else strip[np.sort(rng.choice(len(strip), c1_max, replace=False))]
            c1 = (crop - np.array([c[0], c[1], ground_z])).astype(np.float16)
            r = rows[e['split']]
            r['x0'].append(xc); r['x1'].append(xl); r['x2'].append(map_feature(e))
            r['mask'].append([True, len(pts) >= f.get('lidar_min_points', 10), True])
            r['y'].append(e['label']); r['edge'].append(e['edge']); r['range_m'].append(rng_m)
            r['location'].append(blocks.index(tuple(e['block']))); r['map_age_y'].append(e['map_age_y'])
            r['osm_tier'].append(e['tier']); r['frame'].append(g_id); r['session'].append(ses); r['t'].append(float(fr['t_cam']))
            r['bearing_deg'].append(float(a['bearing_deg'])); r['hazard_kind'].append(KIND[e['hazard_kind']])
            r['cam_projected'].append(projected); r['c1'].append(c1); r['c1_n'].append(len(c1))
    timings['lidar_map_s'] = time.time() - t1

    dtypes = dict(x0=np.float32, x1=np.float32, x2=np.float32, mask=bool, y=np.int64, edge=np.int64,
                  range_m=np.float32, location=np.int64, map_age_y=np.float32, osm_tier=np.int64,
                  frame=np.int64, session=np.int64, t=np.float64, bearing_deg=np.float32, hazard_kind=np.int64, cam_projected=bool)
    arrays, c1 = {}, {}
    for s in SPLITS:
        order = np.lexsort((-np.array(rows[s]['range_m']), np.array(rows[s]['edge'])))  # by edge, far->near
        for k, dt in dtypes.items():
            arrays[f'{s}_{k}'] = np.asarray(rows[s][k], dtype=dt)[order]
        crops = [rows[s]['c1'][i] for i in order]
        c1[f'{s}_points'] = (np.concatenate(crops).astype(np.float16) if crops else np.zeros((0, 3), np.float16))
        c1[f'{s}_offsets'] = np.concatenate([[0], np.cumsum([len(q) for q in crops])]).astype(np.int64)
    np.savez_compressed(cache / 'features.npz', **arrays)
    np.savez_compressed(cache / 'c1_points.npz', **c1)
    meta = dict(views=VIEWS, input_dims=[arrays['train_x0'].shape[1], arrays['train_x1'].shape[1],
                                         arrays['train_x2'].shape[1]],
                classes=cfg['labels']['classes'], splits=SPLITS, map_tags=graph.MAP_TAGS,
                hazard_kind=KIND, sessions=fr_all['names'], frame_id_stride=gnd_io.FRAME_ID_STRIDE, counts={s: dict(rows=int(len(arrays[f'{s}_y'])),
                                                   hazard_rows=int(arrays[f'{s}_y'].sum()),
                                                   edges=int(len(np.unique(arrays[f'{s}_edge']))),
                                                   hazard_edges=int(len(np.unique(
                                                       arrays[f'{s}_edge'][arrays[f'{s}_y'] == 1]))))
                                          for s in SPLITS},
                backbone='timm/vit_small_patch14_dinov2.lvd142m (frozen)',
                params=dict(cam_height_m=cam_h, lidar_buffer_m=buf, c1_max_points=c1_max, c1_buffer_m=c1_buf, lidar_self_filter_m=self_r),
                graph_report=g['report'], timings_s=timings,
                sources={'graph.json': file_sha(work / 'graph.json'),
                         **{f'frames.csv:{n}': file_sha(ses['work'] / 'frames.csv')
                            for n, ses in zip(fr_all['names'], gnd_io.sessions(cfg))},
                         'assoc.csv': file_sha(work / 'assoc.csv'),
                         'map_registration.json': file_sha(gnd_io.GND_CFG / 'map_registration.json'),
                         'osm': file_sha(gnd_io.ROOT / cfg['graph_build']['osm'])})
    (cache / 'metadata.json').write_text(json.dumps(meta, indent=1))
    keep = ('edge', 'way', 'piece', 'tag', 'length_m', 'label', 'hazard_kind', 'tier', 'split', 'block', 'observed',
            'kerb_raised', 'kerb_lowered', 'map_age_y', 'driven_frac', 'label_override')
    edge_table = [{**{k: e[k] for k in keep if k in e}, 'location': blocks.index(tuple(e['block'])),
                   'poly': np.round(e['poly'], 3).tolist()} for _, e in sorted(edges.items())]
    (cache / 'edges.json').write_text(json.dumps(dict(block_m=g['report']['config']['split']['block_m'],
                                                      buffer_m=g['report']['config']['split']['buffer_m'],
                                                      edges=edge_table), default=lambda o: o.item()))
    print(json.dumps(dict(counts=meta['counts'], input_dims=meta['input_dims'], timings_s=timings), indent=1))
    return meta
