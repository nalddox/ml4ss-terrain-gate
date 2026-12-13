"""Edge graph, frame->edge association, labels, tiers and split (layer 0 scaffolding, no learning).

0. Sessions: every session's frames (already in the reference SLAM frame, see gnd_io.sessions) are pooled, so
   an edge seen on both drives is one edge with frames from both. Step 1 uses the reference session only.
1. World->SLAM: rigid 2D fit of GPS fixes (local ENU) to SLAM positions at the same times, then refined by a
   small grid search that maximizes how many OSM footway samples land on GND walkway/stairs pixels
   (registered to SLAM by the ECE 561 transform).
2. Edges: OSM pedestrian ways (footway, steps, path, pedestrian) projected into SLAM, split into pieces of at
   most max_edge_m, kept if within keep_m of the trajectory.
3. Association: frame f observes edge e when the closest edge point is within assoc_range_m and inside
   +-assoc_half_fov_deg of the camera heading.
4. Labels (GND map): see label_edges; edges the robot drove along are overridden to traversable.
5. Tiers (OSM context only): T1 crossing or touches a road; T2 within t2_buffer_m of steps or kerb.
6. Split by location: grid blocks assigned to train/cal/test; edges within split_buffer_m of a block of a
   different split are dropped.
"""
from __future__ import annotations

import csv
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from src import gnd_io

ROOT = gnd_io.ROOT
EARTH_R = 6378137.0
PED = {'footway', 'steps', 'path', 'pedestrian'}
ROAD = {'service', 'residential', 'tertiary', 'tertiary_link', 'primary', 'primary_link', 'secondary',
        'unclassified'}
# Map-view one-hot categories (layer 1 map feature). The last two are node flags along the edge.
MAP_TAGS = ['footway', 'sidewalk', 'crossing', 'steps', 'path', 'other', 'kerb_raised', 'kerb_lowered']


# ---------------------------------------------------------------- OSM
@dataclass
class Way:
    id: int
    tags: dict
    nodes: list
    timestamp: datetime


@dataclass
class Osm:
    nodes: dict                       # id -> (lat, lon)
    node_tags: dict                   # id -> tags (only tagged nodes)
    ways: list = field(default_factory=list)
    as_of: datetime | None = None


def load_osm(path):
    root = ET.parse(path).getroot()
    nodes, node_tags, ways = {}, {}, []
    for n in root.iter('node'):
        nodes[int(n.get('id'))] = (float(n.get('lat')), float(n.get('lon')))
        tags = {t.get('k'): t.get('v') for t in n.iter('tag')}
        if tags:
            node_tags[int(n.get('id'))] = tags
    for w in root.iter('way'):
        tags = {t.get('k'): t.get('v') for t in w.iter('tag')}
        ways.append(Way(int(w.get('id')), tags, [int(nd.get('ref')) for nd in w.iter('nd')],
                        datetime.fromisoformat(w.get('timestamp').replace('Z', '+00:00'))))
    side = Path(str(path) + '.json')
    as_of = None
    if side.exists():
        as_of = datetime.fromisoformat(json.loads(side.read_text())['as_of'].replace('Z', '+00:00'))
    return Osm(nodes, node_tags, ways, as_of)


def enu(latlon, ref):
    """Equirectangular local east/north metres around ref (adequate over ~1 km)."""
    lat, lon = np.radians(np.asarray(latlon, dtype=np.float64)).T
    lat0, lon0 = np.radians(ref)
    return np.stack([(lon - lon0) * math.cos(lat0) * EARTH_R, (lat - lat0) * EARTH_R], 1)


# ---------------------------------------------------------------- world -> SLAM
def rigid_fit(src, dst, weights=None):
    """Least-squares R, t with dst ~ src @ R.T + t (2D, no scale; Kabsch)."""
    w = np.ones(len(src)) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    ms, md = w @ src, w @ dst
    H = ((src - ms) * w[:, None]).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, d]) @ U.T
    return R, md - R @ ms


def apply(R, t, xy):
    return np.asarray(xy) @ R.T + t


def fit_gps(frames, gps, ref):
    """Rigid ENU->SLAM fit from fixes time-matched to the trajectory, with one round of 3-sigma trimming."""
    t_slam, xy_slam = frames['t'], frames['xy']
    ok = (gps['status'] >= 0) & (gps['t'] >= t_slam[0]) & (gps['t'] <= t_slam[-1])
    g = {k: v[ok] for k, v in gps.items()}
    xy = np.stack([np.interp(g['t'], t_slam, xy_slam[:, i]) for i in range(2)], 1)
    e = enu(np.stack([g['lat'], g['lon']], 1), ref)
    keep = np.ones(len(e), bool)
    for _ in range(2):
        R, t = rigid_fit(e[keep], xy[keep])
        res = np.linalg.norm(apply(R, t, e) - xy, axis=1)
        keep = res <= 3 * np.median(res[keep]) * 1.4826
    return R, t, dict(n_fixes=int(len(e)), n_used=int(keep.sum()), rms_m=float(np.sqrt((res[keep] ** 2).mean())),
                      median_m=float(np.median(res[keep])))


def refine_on_map(R, t, samples_enu, good_px, A):
    """Coarse-to-fine search (+-15 m / +-5 deg at 1 m / 1 deg, then +-1 m / +-1 deg at 0.25) of a rigid
    correction maximizing the fraction of OSM pedestrian-way samples on GND walkway/stairs pixels."""
    R1, t1, i1 = _refine(R, t, samples_enu, good_px, A, 15.0, 1.0, 5.0, 1.0)
    R2, t2, i2 = _refine(R1, t1, samples_enu, good_px, A, 1.0, 0.25, 1.0, 0.25)
    return R2, t2, dict(on_walkway_before=i1['on_walkway_before'], on_walkway_after=i2['on_walkway_after'],
                        coarse=i1['correction'], fine=i2['correction'])


def _refine(R, t, samples_enu, good_px, A, search_m, step_m, search_deg, step_deg):
    H, W = good_px.shape
    base = apply(R, t, samples_enu)
    c = base.mean(0)

    def score(dth, dx, dy):
        cs, sn = math.cos(dth), math.sin(dth)
        p = (base - c) @ np.array([[cs, -sn], [sn, cs]]).T + c + (dx, dy)
        uv = np.rint(gnd_io.slam_to_px(A, p)).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        return good_px[uv[ok, 1], uv[ok, 0]].sum() / len(p)

    best = (score(0, 0, 0), 0.0, 0.0, 0.0)
    s0 = best[0]
    for dth in np.radians(np.arange(-search_deg, search_deg + 1e-9, step_deg)):
        for dx in np.arange(-search_m, search_m + 1e-9, step_m):
            for dy in np.arange(-search_m, search_m + 1e-9, step_m):
                s = score(dth, dx, dy)
                if s > best[0]:
                    best = (s, dth, dx, dy)
    s, dth, dx, dy = best
    cs, sn = math.cos(dth), math.sin(dth)
    Rc = np.array([[cs, -sn], [sn, cs]])
    # p' = Rc (R e + t - c) + c + d  =>  R' = Rc R, t' = Rc (t - c) + c + d
    R2, t2 = Rc @ R, Rc @ (t - c) + c + np.array([dx, dy])
    return R2, t2, dict(on_walkway_before=float(s0), on_walkway_after=float(s),
                        correction=dict(deg=float(np.degrees(dth)), dx_m=float(dx), dy_m=float(dy)))


# ---------------------------------------------------------------- helpers
def read_frames(path=gnd_io.WORK / 'frames.csv'):
    rows = list(csv.DictReader(open(path)))
    f = lambda k: np.array([float(r[k]) for r in rows])
    return dict(k=np.array([int(r['k']) for r in rows]), t=f('t_cam'), xy=np.stack([f('x'), f('y')], 1),
                z=f('z'), yaw=f('yaw'), rows=rows)


def read_sessions(cfg):
    """Every session's frames.csv concatenated, reference session first: read_frames fields plus session [n]
    (session index), g [n] (cached frame id, gnd_io.FRAME_ID_STRIDE), work [n] (the session's work dir), and
    n_ref (number of reference-session rows, which come first)."""
    parts = []
    for ses in gnd_io.sessions(cfg):
        f = read_frames(ses['work'] / 'frames.csv')
        f['session'] = np.full(len(f['k']), ses['index'])
        f['g'] = ses['index'] * gnd_io.FRAME_ID_STRIDE + f['k']
        f['work'] = [ses['work']] * len(f['k'])
        parts.append(f)
    out = {k: np.concatenate([f[k] for f in parts]) for k in ('k', 't', 'xy', 'z', 'yaw', 'session', 'g')}
    out['rows'] = [r for f in parts for r in f['rows']]
    out['work'] = [w for f in parts for w in f['work']]
    out['n_ref'] = len(parts[0]['k'])
    out['names'] = [s['name'] for s in gnd_io.sessions(cfg)]
    return out


def read_gps(path=gnd_io.WORK / 'gps.csv'):
    rows = list(csv.DictReader(open(path)))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def densify(poly, step):
    out = [poly[0]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * (i / n) for i in range(1, n + 1)]
    return np.array(out)


def split_polyline(poly, max_len):
    """Split into consecutive pieces of at most max_len (equal lengths per original polyline)."""
    seg = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    total = seg.sum()
    if total < 1e-6:
        return []
    n = max(1, int(math.ceil(total / max_len)))
    cum = np.concatenate([[0], np.cumsum(seg)])
    cuts = np.linspace(0, total, n + 1)
    pieces = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        inside = (cum > a) & (cum < b)
        pts = [np.array([np.interp(a, cum, poly[:, 0]), np.interp(a, cum, poly[:, 1])])]
        pts += list(poly[inside])
        pts.append(np.array([np.interp(b, cum, poly[:, 0]), np.interp(b, cum, poly[:, 1])]))
        pieces.append(np.array(pts))
    return pieces


def point_seg_dist(p, a, b):
    """Distance from points p [n,2] to segment ab, and the closest points."""
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
    q = a + t[:, None] * ab
    return np.linalg.norm(p - q, axis=1), q


def poly_dist(p, poly):
    """Min distance from points p [n,2] to a polyline, and the closest point on it."""
    best_d, best_q = np.full(len(p), np.inf), np.zeros_like(p)
    for a, b in zip(poly[:-1], poly[1:]):
        d, q = point_seg_dist(p, a, b)
        m = d < best_d
        best_d[m], best_q[m] = d[m], q[m]
    return best_d, best_q


def map_tag(way):
    hw, fw = way.tags.get('highway'), way.tags.get('footway')
    if hw == 'steps':
        return 'steps'
    if hw == 'footway' and fw in ('sidewalk', 'crossing'):
        return fw
    if hw == 'footway':
        return 'footway'
    if hw in ('path', 'pedestrian'):
        return 'path'
    return 'other'


# ---------------------------------------------------------------- build
def nearby_tags(osm, R, t, ref):
    """SLAM-frame geometry of OSM context used for tiers and map flags."""
    to_slam = lambda ids: apply(R, t, enu([osm.nodes[i] for i in ids], ref))
    steps, roads = [], []
    for w in osm.ways:
        hw = w.tags.get('highway')
        if hw == 'steps':
            steps.append(to_slam(w.nodes))
        elif hw in ROAD:
            roads.append(to_slam(w.nodes))
    kerb_ids = [i for i, tg in osm.node_tags.items()
                if tg.get('barrier') == 'kerb' or tg.get('kerb') in ('raised', 'regular', 'rolled')]
    lowered_ids = [i for i, tg in osm.node_tags.items() if tg.get('kerb') in ('lowered', 'flush')]
    pts = lambda ids: to_slam(ids) if ids else np.zeros((0, 2))
    return dict(steps=steps, roads=roads, kerb=pts(kerb_ids), lowered=pts(lowered_ids))


def min_dist_to(polys, p):
    if not polys:
        return np.full(len(p), np.inf)
    return np.min([poly_dist(p, q)[0] for q in polys], axis=0)


def build_edges(osm, R, t, ref, traj_xy, cfg_g):
    from scipy.spatial import cKDTree
    tree = cKDTree(traj_xy)
    edges = []
    for w in osm.ways:
        if w.tags.get('highway') not in PED or len(w.nodes) < 2:
            continue
        poly = apply(R, t, enu([osm.nodes[i] for i in w.nodes], ref))
        if tree.query(poly.mean(0))[0] > cfg_g['keep_m'] + 200:   # cheap reject far ways
            continue
        for j, piece in enumerate(split_polyline(poly, cfg_g['max_edge_m'])):
            dense = densify(piece, 0.5)
            if tree.query(dense)[0].min() > cfg_g['keep_m']:
                continue
            edges.append(dict(edge=len(edges), way=w.id, piece=j, tag=map_tag(w), poly=piece,
                              length_m=float(np.linalg.norm(np.diff(piece, axis=0), axis=1).sum()),
                              way_timestamp=w.timestamp.isoformat()))
    return edges


def label_edges(edges, A, mpp, cls, cfg_l):
    """Edge e is hazard when at least min_hits interior centerline samples (every 0.25 m, more than end_m from
    either end) lie within tol_m of GND yellow (stairs-or-curb) pixels. Contact only at an end node belongs to
    the adjacent edge (e.g. the steps way a footway leads into). hazard_kind records whether the nearby yellow is a stairs blob or a curb
    strip (split_yellow); both are one hazard class."""
    from scipy import ndimage
    yellow = cls['stairs_or_curb']
    stairs, _ = gnd_io.split_yellow(yellow, mpp)
    dist = ndimage.distance_transform_edt(~yellow) * mpp
    H, W = yellow.shape
    for e in edges:
        p = densify(e['poly'], 0.25)
        uv = np.rint(gnd_io.slam_to_px(A, p)).astype(int)
        ok = (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        d = np.full(len(p), np.inf)
        d[ok] = dist[uv[ok, 1], uv[ok, 0]]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        interior = (s >= cfg_l['end_m']) & (s <= s[-1] - cfg_l['end_m'])
        hits = (d <= cfg_l['tol_m']) & interior
        e['hazard_hits'] = int(hits.sum())
        e['label'] = int(e['hazard_hits'] >= cfg_l['min_hits'])
        r = int(math.ceil(cfg_l['tol_m'] / mpp))
        near_stairs = False
        for u, v in uv[ok & hits]:
            if stairs[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].any():
                near_stairs = True
                break
        e['hazard_kind'] = ('stairs' if near_stairs else 'curb') if e['label'] else 'none'
        e['on_mapped_px'] = float(ok.mean())
    return edges


def tier_edges(edges, ctx, cfg_t):
    for e in edges:
        p = densify(e['poly'], 0.5)
        d_steps = min_dist_to(ctx['steps'], p).min() if e['tag'] != 'steps' else 0.0
        d_kerb = np.linalg.norm(ctx['kerb'][None] - p[:, None], axis=2).min() if len(ctx['kerb']) else np.inf
        d_low = np.linalg.norm(ctx['lowered'][None] - p[:, None], axis=2).min() if len(ctx['lowered']) else np.inf
        d_road = min_dist_to(ctx['roads'], p).min()
        e['kerb_raised'] = int(d_kerb <= 2.0)
        e['kerb_lowered'] = int(d_low <= 2.0)
        if min(d_steps, d_kerb) <= cfg_t['t2_buffer_m']:
            e['tier'] = 2
        elif e['tag'] == 'crossing' or d_road <= cfg_t.get('t1_road_m', 2.0):
            e['tier'] = 1
        else:
            e['tier'] = 0
    return edges


def split_edges(edges, cfg_s, seed):
    """By-location split on block_m grid blocks. Blocks are ordered by hazard count (ties shuffled with the
    seed) and dealt in the pattern train,cal,train,test so every split gets hazards. An edge is dropped
    (split 'buffer') if any point within buffer_m of it falls in a block of another split."""
    rng = np.random.default_rng(seed)
    b = cfg_s['block_m']
    block = lambda xy: tuple(np.floor(np.asarray(xy) / b).astype(int))
    blocks = {}
    for e in edges:
        blocks.setdefault(block(e['poly'].mean(0)), []).append(e)
    keys = list(blocks)
    haz = np.array([sum(x['label'] for x in blocks[k] if x.get('observed', True)) for k in keys])
    order = np.lexsort((rng.permutation(len(keys)), -haz))
    pattern = ['train', 'cal', 'train', 'test']
    assign = {keys[i]: pattern[j % len(pattern)] for j, i in enumerate(order)}
    buf = cfg_s['buffer_m']
    offs = np.array([[0, 0], [buf, 0], [-buf, 0], [0, buf], [0, -buf]])
    for e in edges:
        own = assign[block(e['poly'].mean(0))]
        p = densify(e['poly'], 1.0)
        other = {assign.get(block(q + o), own) for q in p for o in offs}
        e['block'] = [int(v) for v in block(e['poly'].mean(0))]
        e['split'] = own if other == {own} else 'buffer'
    return edges


def associate(edges, frames, cfg_a):
    """Rows (frame index i, edge, range_m, bearing_deg, cx, cy): closest edge point within range and FOV."""
    rows = []
    xy, yaw = frames['xy'], frames['yaw']
    for e in edges:
        dense = densify(e['poly'], 0.25)
        lo, hi = dense.min(0) - cfg_a['range_m'], dense.max(0) + cfg_a['range_m']
        cand = np.flatnonzero(((xy >= lo) & (xy <= hi)).all(1))
        if not len(cand):
            continue
        d = np.linalg.norm(dense[None] - xy[cand, None], axis=2)          # [n_cand, n_pts]
        rel = dense[None] - xy[cand, None]
        bearing = np.degrees(np.arctan2(rel[..., 1], rel[..., 0]) - yaw[cand, None])
        bearing = (bearing + 180) % 360 - 180
        visible = (d <= cfg_a['range_m']) & ((np.abs(bearing) <= cfg_a['half_fov_deg']) | (d <= 1.0))
        for ci, i in enumerate(cand):
            if not visible[ci].any():
                continue
            j = np.argmin(np.where(visible[ci], d[ci], np.inf))
            rows.append((int(i), e['edge'], float(d[ci, j]), float(bearing[ci, j]), *map(float, dense[j])))
    rows.sort()
    return rows


def render_overlay(path, rgb, A, edges, traj_xy, scale=0.25):
    """Debug PNG: GND map, trajectory (magenta), edges coloured by label (green traversable, red hazard,
    grey buffer)."""
    from PIL import Image, ImageDraw
    uv_all = np.concatenate([gnd_io.slam_to_px(A, e['poly']) for e in edges] + [gnd_io.slam_to_px(A, traj_xy)])
    lo = np.maximum(uv_all.min(0) - 150, 0).astype(int)
    hi = np.minimum(uv_all.max(0) + 150, rgb.shape[1::-1]).astype(int)
    crop = Image.fromarray(rgb[lo[1]:hi[1], lo[0]:hi[0]])
    crop = crop.resize((int(crop.width * scale), int(crop.height * scale)))
    dr = ImageDraw.Draw(crop)
    f = lambda xy: [tuple(p) for p in ((gnd_io.slam_to_px(A, xy) - lo) * scale)]
    dr.line(f(traj_xy), fill=(255, 0, 255), width=1)
    for e in edges:
        col = (128, 128, 128) if e['split'] == 'buffer' else ((220, 0, 0) if e['label'] else (0, 160, 0))
        dr.line(f(e['poly']), fill=col, width=3)
    crop.save(path)


def build(cfg, work=gnd_io.WORK):
    """Writes work/graph.json (transform, edges, report) and work/assoc.csv; returns the report."""
    g = cfg.get('graph_build', {})
    cfg_g = dict(max_edge_m=g.get('max_edge_m', 10.0), keep_m=g.get('keep_m', 15.0))
    cfg_a = dict(range_m=g.get('assoc_range_m', 12.0), half_fov_deg=g.get('assoc_half_fov_deg', 50.0))
    cfg_l = dict(tol_m=g.get('label_tol_m', 0.75), min_hits=g.get('label_min_hits', 2),
                 end_m=g.get('label_end_m', 1.0))
    cfg_s = dict(block_m=g.get('split_block_m', 80.0), buffer_m=g.get('split_buffer_m', 3.0))
    cfg_t = dict(t2_buffer_m=cfg['tiers']['t2_buffer_m'], t1_road_m=g.get('t1_road_m', 2.0))
    from scipy.spatial import cKDTree

    frames = read_sessions(cfg)
    ref_frames = {k: frames[k][:frames['n_ref']] for k in ('t', 'xy')}
    gps = read_gps(gnd_io.sessions(cfg)[0]['work'] / 'gps.csv')
    osm = load_osm(ROOT / g.get('osm', 'data/osm/umd_mckeldin.osm'))
    ref = (float(np.median(gps['lat'])), float(np.median(gps['lon'])))
    R, t, gps_info = fit_gps(ref_frames, gps, ref)

    rgb, alpha = gnd_io.load_map_rgb()
    cls = gnd_io.map_classes(rgb, alpha)
    A, mpp = gnd_io.map_registration()
    samples = np.concatenate([densify(np.array([osm.nodes[n] for n in w.nodes]), 1e-5)
                              for w in osm.ways if w.tags.get('highway') in PED])
    e_s = enu(samples, ref)
    near = cKDTree(ref_frames['xy']).query(apply(R, t, e_s))[0] < 60
    R, t, refine_info = refine_on_map(R, t, e_s[near], cls['walkway'] | cls['stairs_or_curb'], A)

    edges = build_edges(osm, R, t, ref, frames['xy'], cfg_g)
    edges = label_edges(edges, A, mpp, cls, cfg_l)
    # The robot was driven on traversable ground: an edge it drove along (>= 80% of the centreline within 1.5 m
    # of the trajectory) is traversable for this robot whatever the map says (e.g. a curb ramp inside GND's
    # continuous curb line).
    traj = cKDTree(frames['xy'])
    overrides = []
    for e in edges:
        e['driven_frac'] = float((traj.query(densify(e['poly'], 0.25))[0] <= 1.5).mean())
        if e['label'] and e['driven_frac'] >= 0.8:
            e['label'], e['label_override'], e['hazard_kind'] = 0, 'driven', 'none'
            overrides.append(e['edge'])
    edges = tier_edges(edges, nearby_tags(osm, R, t, ref), cfg_t)
    assoc = associate(edges, frames, cfg_a)
    observed = {a[1] for a in assoc}
    for e in edges:
        e['observed'] = e['edge'] in observed
        e['map_age_y'] = (osm.as_of - datetime.fromisoformat(e['way_timestamp'])).days / 365.25
    edges = split_edges(edges, cfg_s, cfg['seed'])

    by_edge = {}
    for i, eid, rng_m, *_ in assoc:
        by_edge.setdefault(eid, []).append(rng_m)
    ses_of = {}
    for i, eid, *_ in assoc:
        ses_of.setdefault(eid, set()).add(int(frames['session'][i]))
    report = dict(gps_fit=gps_info, map_refine=refine_info, n_edges=len(edges), n_assoc=len(assoc),
                  label_overrides_driven=overrides,
                  sessions={name: dict(frames=int((frames['session'] == j).sum()),
                                       assoc=int(sum(frames['session'][a[0]] == j for a in assoc)),
                                       edges_observed=int(sum(j in v for v in ses_of.values())))
                            for j, name in enumerate(frames['names'])},
                  edges_observed_by_all_sessions=int(sum(len(v) == len(frames['names']) for v in ses_of.values())),
                  config=dict(graph=cfg_g, assoc=cfg_a, label=cfg_l, split=cfg_s, tiers=cfg_t))
    for s in ('train', 'cal', 'test', 'buffer'):
        es = [e for e in edges if e['split'] == s]
        seen = [e for e in es if e['edge'] in by_edge]
        report[s] = dict(edges=len(es), observed=len(seen), hazard=sum(e['label'] for e in seen),
                         hazard_stairs=sum(e['hazard_kind'] == 'stairs' for e in seen),
                         rows=sum(len(by_edge[e['edge']]) for e in seen),
                         hazard_rows=sum(len(by_edge[e['edge']]) for e in seen if e['label']),
                         hazard_rows_within_5m=sum(sum(r <= 5 for r in by_edge[e['edge']]) for e in seen
                                                   if e['label']),
                         tiers=[int(sum(e['tier'] == k for e in seen)) for k in range(3)])
    out = dict(ref_latlon=ref, R=R.tolist(), t=t.tolist(), report=report,
               edges=[{**e, 'poly': e['poly'].round(3).tolist()} for e in edges])
    (work / 'graph.json').write_text(json.dumps(out, indent=1, default=lambda o: o.item()))
    with open(work / 'assoc.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['i', 'k', 'session', 'edge', 'range_m', 'bearing_deg', 'cx', 'cy'])   # i: read_sessions row, k: cached frame id
        for i, eid, rng_m, brg, cx, cy in assoc:
            w.writerow([i, frames['g'][i], frames['session'][i], eid, f'{rng_m:.3f}', f'{brg:.2f}', f'{cx:.3f}', f'{cy:.3f}'])
    render_overlay(work / 'graph_overlay.png', rgb, A, edges, frames['xy'])
    print(json.dumps(report, indent=1))
    return report
