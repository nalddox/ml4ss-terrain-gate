"""One-time import of GND artifacts already produced by the author's ECE 561 project.

ECE 561 registered the GND UMD map 3 traversability map (UMD_map3.png) to the north-session SLAM
frame (similarity search: SLAM trajectory onto walkway classes plus LiDAR walls onto the red obstacle
class; ~97.5% of the trajectory lands on walkway, ~1 m slack) and saved the camera intrinsics.
This script copies those small files into config/gnd/ and records their SHA-256 and source path in
config/gnd/provenance.json, so the transform used for labels is pinned and auditable.

Usage: python -m utilities.import_ece561 [--src ~/ece561/project] [--overwrite]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'config' / 'gnd'
FILES = {
    'map_registration.json': 'data/gnd/map_registration.json',
    'map_registration_overlay.jpg': 'data/gnd/map_registration_overlay.jpg',
    'camera_info.json': 'data/gnd/camera_info.json',
    'stairs_encounters.csv': 'data/labels/gnd_stairs_encounters.csv',
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--src', type=Path, default=Path('~/ece561/project').expanduser())
    ap.add_argument('--overwrite', action='store_true')
    args = ap.parse_args(argv)
    DEST.mkdir(parents=True, exist_ok=True)
    record = {'source_project': 'ECE 561 stair/curb detection (same author)',
              'imported_at_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
              'files': {}}
    for name, rel in FILES.items():
        src, dst = args.src / rel, DEST / name
        if not src.exists():
            raise SystemExit(f'missing source file: {src}')
        if dst.exists() and not args.overwrite and sha256(dst) != sha256(src):
            raise SystemExit(f'{dst} exists and differs; pass --overwrite')
        shutil.copy2(src, dst)
        record['files'][name] = {'source': rel, 'sha256': sha256(dst), 'bytes': dst.stat().st_size}
    (DEST / 'provenance.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
