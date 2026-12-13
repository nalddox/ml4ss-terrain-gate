# Multimodal Confidence Estimation of Edge Traversability

ECE 532 (Fall 2026) final project. A wheeled robot follows a pre-planned route whose map may be stale. For each
route edge it fuses camera, LiDAR and map evidence into a calibrated opinion (belief + uncertainty) that the
edge is traversable, and a fail-closed gate decides to **act**, **defer** (take a closer frame), or **repair**
(drop the edge and replan). When no admissible route remains the robot **hands off** to an operator (simulated
from the GND labels). Every decision is written to a machine-readable receipt.

Data: [GND](https://cs.gmu.edu/~xiao/Research/GND/) (CC0), UMD map 3 (McKeldin Mall), north and south sessions
pooled into one edge graph (an edge seen on both drives is one edge with frames from both). Map
prior: OpenStreetMap (ODbL, `data/osm/`).

## Setup (CPU only, no GPU or paid API)

```bash
conda env create -f environment.yml          # Python 3.11, pinned by requirements-lock.txt
conda activate ece532-project-fall2026
```

The committed feature cache (`data/cache/`) is all the CPU evaluation needs: no bags and no network after
setup.

## Reproduction gate

```bash
pytest -q
python -m src.run --config config/smoke.yaml --device cpu
python -m src.evaluate --config config/cpu.yaml --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
```

**Evaluation protocol.** `config/cpu.yaml` uses 5-fold location cross-validation (`src/cv.py`). The 80 m location
blocks are dealt into folds balanced by hazard count. Training and calibration edges within 3 m of a held-out block
are dropped, so all 761 cached edges (86 hazard) are scored exactly once. `config/smoke.yaml` uses the cache's
fixed train/cal/test split.

Outputs go under `experiments/<smoke|cpu>/`:

| File | Contents |
|---|---|
| `results.json` | Per-seed results |
| `metrics.json`, `tables.md` | Task metrics and policy metrics, reported separately |
| `decisions_<condition>.json` | Per-edge gate decisions |
| `attribution_<condition>.json` | A3: per edge (receipt policy, seed 0), the smallest source sets (camera, LiDAR, map, C1, C2) whose removal flips the gate decision (`src/attribution.py`) |
| `routes_<condition>.json` | Simulated routes per policy (seed 0): traversed edges, repairs, handoffs, operator assists (`src/route.py`) |
| `receipt.json` | Receipt; also copied to `experiments/receipt.json` |
| `compute.json` | Wall time per stage, peak RSS, and the evaluator's own cost |

## Rebuilding the cache from the bags (one-time, optional)

This needs the GND bags `UMD_map3_1_mckeldin_north_chunk04..14.bag` and `UMD_map3.png` in
`data/umd-north-campus/`, `UMD_map3_2_mckeldin_south_chunk04..13.bag` in `data/umd-south-campus/`, and the SLAM
releases in `data/3_1_0822_mckeldin_north/` and `data/3_2_0822_mckeldin_south/` (paths in `data.sessions`).
Poses are expressed in the north SLAM frame; the south session is mapped into it by the pinned rigid transform
`config/gnd/south_to_north.json`.

```bash
python -m src.build_cache --config config/cpu.yaml --stage extract --session north   # bags -> data/gnd/
python -m src.build_cache --config config/cpu.yaml --stage extract --session south   # bags -> data/gnd_south/
python -m src.build_cache --config config/cpu.yaml --stage graph     # OSM edges over both drives, association, labels, split
HF_HUB_OFFLINE=1 python -m src.build_cache --config config/cpu.yaml --stage features   # frozen features -> data/cache/
```

The features stage uses the frozen DINOv2 ViT-S/14 weights (`timm/vit_small_patch14_dinov2.lvd142m`). Fetch
them once with network access by running the stage without `HF_HUB_OFFLINE=1`.

The registration of the GND map to the SLAM frame and the camera intrinsics are pinned in `config/gnd/`.
They were imported once with `python -m utilities.import_ece561`; see `config/gnd/provenance.json`.

## Layout

| Layer | Code |
|---|---|
| 0 Scaffolding | `src/gnd_io.py`, `src/graph.py`, `src/build_cache.py` |
| Evaluation protocol | `src/cv.py` (location folds; edge table `data/cache/edges.json`) |
| 1 Frozen features | `src/features.py` |
| 2 Fusion | `src/fusion.py` (A2 models + TMC), `src/train.py` |
| 3 Harness | `src/checkers.py` (C1 step height, C2 conflict), `src/gate.py`, `src/receipt.py`, `src/corruption.py` (`map_flip`) |
| Entry points | `src/run.py`, `src/evaluate.py`, `src/metrics.py` |
