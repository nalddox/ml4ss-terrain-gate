"""Bag -> cache adapter (layer 0 + layer 1). Needs the raw GND bags; run once, the grader does not.

Stages (each reads the previous stage's outputs from the session work dirs, data/gnd/ and data/gnd_south/):
  extract   one session's bags -> <work>/frames/<k>.jpg (raw camera), <work>/scans/<k>.npy (LiDAR xyz, sensor
            frame, float32), <work>/frames.csv (one row per 1/rate_hz grid slot inside the SLAM window, with
            poses interpolated and expressed in the reference (north) SLAM frame), <work>/gps.csv (all fixes in
            the window).
  graph     OSM -> one edge graph over every session's trajectory in the reference SLAM frame, frame->edge
            association, labels, tiers, split (src/graph.py) -> data/gnd/.
  features  frozen camera / LiDAR / map features -> data/cache/ (src/features.py).

  python -m src.build_cache --config config/cpu.yaml --stage extract --session south [--limit-bags N]
  python -m src.build_cache --config config/cpu.yaml --stage graph
  python -m src.build_cache --config config/cpu.yaml --stage features
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import yaml

from src import gnd_io


def extract(cfg, session, limit_bags=None):
    from PIL import Image
    from rosbags.highlevel import AnyReader

    ses = {s['name']: s for s in gnd_io.sessions(cfg)}[session]
    out = ses['work']
    rate = float(cfg['data']['rate_hz'])
    bags = gnd_io.bag_paths(*ses['chunks'], bag_dir=ses['bag_dir'])[:limit_bags]
    at, t0, t1 = gnd_io.pose_interpolator(ses['slam_dir'], ses['to_ref'])
    max_range = float(cfg['data'].get('scan_max_range_m', 25.0))
    (out / 'frames').mkdir(parents=True, exist_ok=True)
    (out / 'scans').mkdir(parents=True, exist_ok=True)
    # Grid slot k covers [t0 + k/rate, t0 + (k+1)/rate); keep the first camera and the first LiDAR message
    # in each slot. Overlapping chunks repeat byte-identical messages; the per-slot "first only" rule and
    # the seen-stamp set dedupe them.
    cam, lid, gps, seen = {}, {}, [], set()
    start = time.time()
    for bag in bags:
        with AnyReader([bag]) as r:
            if r.end_time / 1e9 < t0 or r.start_time / 1e9 > t1:
                continue
            topics = {'/camera', '/ouster/points', '/mavros/global_position/raw/fix'}
            conns = [c for c in r.connections if c.topic in topics]
            for c, t, raw in r.messages(connections=conns):
                ts = t / 1e9
                if not t0 <= ts <= t1 or (c.topic, t) in seen:
                    continue
                seen.add((c.topic, t))
                if c.topic == '/mavros/global_position/raw/fix':
                    m = r.deserialize(raw, c.msgtype)
                    gps.append((ts, m.latitude, m.longitude, m.altitude, m.position_covariance[0],
                                m.position_covariance[4], m.status.status))
                    continue
                k = int((ts - t0) * rate)
                slot = cam if c.topic == '/camera' else lid
                if k in slot:
                    continue
                m = r.deserialize(raw, c.msgtype)
                if c.topic == '/camera':
                    Image.fromarray(gnd_io.image_rgb(m)).save(out / 'frames' / f'{k:05d}.jpg', quality=95)
                else:
                    xyz = gnd_io.pointcloud2_xyz(m)
                    xyz = xyz[np.linalg.norm(xyz[:, :2], axis=1) <= max_range]
                    np.save(out / 'scans' / f'{k:05d}.npy', xyz.astype(np.float32))
                slot[k] = (ts, bag.name)
        print(f'{bag.name}: camera {len(cam)} lidar {len(lid)} gps {len(gps)} '
              f'({time.time() - start:.0f} s)', flush=True)

    keys = sorted(set(cam) & set(lid))
    t_cam = np.array([cam[k][0] for k in keys])
    t_lid = np.array([lid[k][0] for k in keys])
    p_cam, q_cam, g_cam = at(t_cam)
    p_lid, q_lid, g_lid = at(t_lid)
    with open(out / 'frames.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['k', 'bag', 't_cam', 't_lidar', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw', 'yaw', 'pose_gap_s',
                    'lx', 'ly', 'lz', 'lqx', 'lqy', 'lqz', 'lqw', 'lidar_pose_gap_s'])
        yaw = gnd_io.yaw_from_quat(q_cam)
        for i, k in enumerate(keys):
            w.writerow([k, cam[k][1], f'{t_cam[i]:.6f}', f'{t_lid[i]:.6f}', *p_cam[i], *q_cam[i], yaw[i],
                        g_cam[i], *p_lid[i], *q_lid[i], g_lid[i]])
    with open(out / 'gps.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['t', 'lat', 'lon', 'alt', 'var_e', 'var_n', 'status'])
        w.writerows(sorted(gps))
    print(f'frames with camera and LiDAR: {len(keys)}; gps fixes {len(gps)}; '
          f'unpaired camera {len(set(cam) - set(lid))}, LiDAR {len(set(lid) - set(cam))}')


def main(argv=None):
    ap = argparse.ArgumentParser(description='Build the GND cache from bags (one-time).')
    ap.add_argument('--config', default='config/cpu.yaml')
    ap.add_argument('--stage', choices=['extract', 'graph', 'features'], required=True)
    ap.add_argument('--session', default=None, help='extract: session name from data.sessions (default: first)')
    ap.add_argument('--limit-bags', type=int, default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.stage == 'extract':
        extract(cfg, args.session or gnd_io.sessions(cfg)[0]['name'], args.limit_bags)
    elif args.stage == 'graph':
        from src import graph
        graph.build(cfg)
    else:
        from src import features
        features.build(cfg)


if __name__ == '__main__':
    main()
