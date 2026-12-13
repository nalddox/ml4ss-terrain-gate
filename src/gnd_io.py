"""GND file access and geometry helpers (layer 0 scaffolding, no learning).

Sources are read-only:
  data/umd-north-campus/          bags (UMD_map3_1_mckeldin_north_chunkNN.bag) and UMD_map3.png
  data/3_1_0822_mckeldin_north/   SLAM release: times.txt, optimized_poses.txt (LiDAR body in the map frame)
  data/umd-south-campus/, data/3_2_0822_mckeldin_south/   the same for the south session
  config/gnd/                     map registration and camera intrinsics (imported from ECE 561, pinned), and
                                  south_to_north.json (south SLAM frame -> north SLAM frame)
Sessions come from cfg['data']['sessions'] (see sessions()); the first is the reference frame. All poses are
expressed in the reference SLAM frame. Derived files go to each session's work dir (data/gnd/, data/gnd_south/;
gitignored). Ported from the author's ECE 561 project (numpy only, no cv2).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BAG_DIR = ROOT / 'data' / 'umd-north-campus'
SLAM_DIR = ROOT / 'data' / '3_1_0822_mckeldin_north'
MAP_PNG = BAG_DIR / 'UMD_map3.png'
GND_CFG = ROOT / 'config' / 'gnd'
WORK = ROOT / 'data' / 'gnd'

# UMD_map3.png legend (RGB); the PNG uses off-pure colours, so classify by thresholds (see map_classes).
MAP_RGB = {'walkway': (255, 255, 255), 'road': (0, 0, 255), 'obstacle': (255, 0, 0),
           'offroad': (0, 255, 0), 'stairs_or_curb': (255, 255, 0)}


# Cached frame id = session index * FRAME_ID_STRIDE + 2 Hz slot k (north ids equal k).
FRAME_ID_STRIDE = 10000


def ref_transform(path):
    """4x4 rigid transform from a {rot_deg, t} json (rotation about z), or None."""
    if path is None:
        return None
    d = json.loads((ROOT / path).read_text())
    th = np.radians(float(d['rot_deg']))
    T = np.eye(4)
    T[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
    T[:3, 3] = d['t']
    return T


def sessions(cfg):
    """Recording sessions of the cache, reference first: dicts with name, index, bag_dir, slam_dir, chunks
    (first, last), work (Path) and to_ref (4x4 or None). Configs without data.sessions mean the north session."""
    d = cfg['data']
    raw = d.get('sessions') or [dict(name='north', bag_dir=str(BAG_DIR.relative_to(ROOT)),
                                     slam_dir=str(SLAM_DIR.relative_to(ROOT)), bags=d['bags'],
                                     work=str(WORK.relative_to(ROOT)))]
    out = []
    for i, s in enumerate(raw):
        b = s['bags'][0] if isinstance(s['bags'], list) else s['bags']
        a, z = str(b).replace('chunk', '').split('..')
        out.append(dict(name=s['name'], index=i, bag_dir=ROOT / s['bag_dir'], slam_dir=ROOT / s['slam_dir'],
                        chunks=(int(a), int(z)), work=ROOT / s['work'], to_ref=ref_transform(s.get('to_ref'))))
    if out[0]['to_ref'] is not None:
        raise ValueError('the first session is the reference frame and takes no to_ref')
    return out


def bag_paths(first=4, last=14, bag_dir=BAG_DIR):
    """Bag chunks first..last (inclusive), in order."""
    out = []
    for p in sorted(Path(bag_dir).glob('*_chunk*.bag')):
        k = int(re.search(r'chunk(\d+)\.bag$', p.name).group(1))
        if first <= k <= last:
            out.append(p)
    return out


def slam_poses(slam_dir=SLAM_DIR, to_ref=None):
    """(t [N] s, T [N,4,4]) of the optimized SLAM trajectory, left-multiplied by to_ref (4x4) if given."""
    t = np.loadtxt(Path(slam_dir) / 'times.txt')
    P = np.loadtxt(Path(slam_dir) / 'optimized_poses.txt').reshape(-1, 3, 4)
    T = np.tile(np.eye(4), (len(P), 1, 1))
    T[:, :3, :] = P
    if to_ref is not None:
        T = to_ref @ T
    return t, T


def pose_interpolator(slam_dir=SLAM_DIR, to_ref=None):
    """Returns at(ts) -> (pos [n,3], quat xyzw [n,4], gap_s [n]) and the SLAM window (t0, t1)."""
    from scipy.spatial.transform import Rotation, Slerp
    t, T = slam_poses(slam_dir, to_ref)
    slerp = Slerp(t, Rotation.from_matrix(T[:, :3, :3]))

    def at(ts):
        ts = np.clip(np.asarray(ts, dtype=np.float64), t[0], t[-1])
        pos = np.stack([np.interp(ts, t, T[:, k, 3]) for k in range(3)], 1)
        gap = np.abs(ts[:, None] - t[None]).min(1)
        return pos, slerp(ts).as_quat(), gap
    return at, float(t[0]), float(t[-1])


def quat_to_matrix(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def yaw_from_quat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_euler('zyx')[..., 0]


def map_registration(path=GND_CFG / 'map_registration.json'):
    """A [2,3]: SLAM (x, y) metres -> UMD_map3.png pixel (u, v); plus metres per pixel."""
    d = json.loads(Path(path).read_text())
    return np.array(d['A'], dtype=np.float64), float(d['map_m_per_px'])


def slam_to_px(A, xy):
    xy = np.asarray(xy, dtype=np.float64)
    return xy @ A[:, :2].T + A[:, 2]


def px_to_slam(A, uv):
    uv = np.asarray(uv, dtype=np.float64)
    return (uv - A[:, 2]) @ np.linalg.inv(A[:, :2]).T


def load_map_rgb(path=MAP_PNG):
    from PIL import Image
    im = Image.open(path)
    rgba = np.asarray(im.convert('RGBA'))
    return rgba[..., :3], rgba[..., 3] > 0


def map_classes(rgb, alpha):
    """Boolean masks per class. Thresholds match ECE 561 (there in BGR order)."""
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    yellow = (r >= 180) & (g >= 180) & (b <= 120)
    obstacle = (r >= 180) & (g <= 90) & (b <= 90)
    road = (b >= 180) & (r <= 90) & (g <= 120)
    offroad = (g >= 180) & (r <= 120) & (b <= 120)
    walkway = (r >= 200) & (g >= 200) & (b >= 200)
    return {k: v & alpha for k, v in dict(stairs_or_curb=yellow, obstacle=obstacle, road=road,
                                           offroad=offroad, walkway=walkway).items()}


def split_yellow(yellow, m_per_px=0.1, open_r_m=1.3):
    """Stairs = yellow blobs that survive an opening of radius open_r_m (geodesic reconstruction restores
    their extent); curb = the thin remainder. Hazard uses the union; the split is for reporting only."""
    from scipy import ndimage
    r = int(round(open_r_m / m_per_px))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = xx ** 2 + yy ** 2 <= r * r
    seed = ndimage.binary_opening(yellow, structure=disk)
    lab, _ = ndimage.label(yellow, structure=np.ones((3, 3)))
    keep = np.unique(lab[seed])
    stairs = np.isin(lab, keep[keep > 0])
    return stairs, yellow & ~stairs


def camera_info(path=GND_CFG / 'camera_info.json'):
    d = json.loads(Path(path).read_text())
    return np.array(d['K']).reshape(3, 3), np.array(d['D']), int(d['width']), int(d['height'])


def distort_normalized(xn, yn, D):
    """plumb_bob forward model on normalized coordinates."""
    k1, k2, p1, p2, k3 = D
    r2 = xn ** 2 + yn ** 2
    radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = xn * radial + 2 * p1 * xn * yn + p2 * (r2 + 2 * xn ** 2)
    yd = yn * radial + p1 * (r2 + 2 * yn ** 2) + 2 * p2 * xn * yn
    return xd, yd


def undistort_maps(K, D, out_w=224, out_h=168, hfov_deg=90.0):
    """Sampling maps (src_x, src_y) [out_h,out_w] for an undistorted pinhole view hfov_deg wide (square
    pixels; 224x168 = 16x12 DINOv2 patches), and its intrinsics K_out."""
    f = (out_w / 2) / np.tan(np.radians(hfov_deg) / 2)
    cx, cy = (out_w - 1) / 2, (out_h - 1) / 2
    v, u = np.mgrid[0:out_h, 0:out_w].astype(np.float64)
    xd, yd = distort_normalized((u - cx) / f, (v - cy) / f, D)
    src_x = K[0, 0] * xd + K[0, 2]
    src_y = K[1, 1] * yd + K[1, 2]
    K_out = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    return src_x, src_y, K_out


def pointcloud2_xyz(msg):
    """x, y, z float32 [n,3] from a sensor_msgs/PointCloud2, dropping NaN and zero returns."""
    off = {f.name: f.offset for f in msg.fields}
    raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
    xyz = np.stack([raw[:, off[k]:off[k] + 4].copy().view('<f4')[:, 0] for k in 'xyz'], 1)
    ok = np.isfinite(xyz).all(1) & (np.abs(xyz).sum(1) > 1e-3)
    return xyz[ok]


def image_rgb(msg):
    a = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, -1)[:, :, :3]
    return a.copy() if msg.encoding.startswith('rgb') else a[:, :, ::-1].copy()
