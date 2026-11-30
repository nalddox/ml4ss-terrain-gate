"""Deterministic missingness and corruption utilities (from ECE 532 A2).

Project injections: map_flip (stale map), camera_swap (with map_flip: adversarial), lidar_dropout (missing LiDAR)."""
import torch

def drop_modalities(features, indices):
    mask=torch.ones((len(features[0]),len(features)),dtype=torch.bool,device=features[0].device)
    mask[:,list(indices)]=False
    return [torch.where(mask[:,m,None],x,torch.zeros_like(x)) for m,x in enumerate(features)],mask

def gaussian_corruption(features, modality, sigma=0.5, seed=0):
    if sigma < 0:
        raise ValueError('sigma must be nonnegative')
    result=[x.clone() for x in features]
    generator=torch.Generator(device=result[modality].device).manual_seed(seed)
    noise=torch.randn(result[modality].shape,generator=generator,device=result[modality].device)
    result[modality] += sigma*noise
    return result

def modality_dropout(n, modalities, probability=0.2, seed=0, device='cpu'):
    if n < 1 or modalities < 1 or not 0 <= probability <= 1:
        raise ValueError('Invalid dropout arguments')
    g=torch.Generator(device=device).manual_seed(seed)
    mask=torch.rand((n,modalities),generator=g,device=device)>=probability
    empty=~mask.any(1)
    mask[empty,torch.randint(modalities,(int(empty.sum()),),generator=g,device=device)]=True
    return mask


# ------------------------------------------------------------------ project injections
def map_flip(x_map, labels, edges, osm_tier, map_age_y, map_tags, fraction=1.0, age_y=8.0, seed=0):
    """Stale-map injection (Lambert & Hays style): the map entry of a seeded `fraction` of hazard edges is
    rewritten as an ordinary footway (tag -> 'footway', kerb flags cleared) and loses the OSM context that set
    its tier (tier -> T0). Sensor views are untouched.

    Label age: the whole map is treated as an `age_y`-year-old survey, so EVERY row gets age `age_y`, not only
    the flipped ones. Ageing only the flipped (all-hazard) edges would make age a label leak that an
    age-discounted map could exploit. age_y=None keeps the real OSM ages.

    Works on numpy arrays of one split. Returns (x_map', osm_tier', map_age_y', flipped edge ids)."""
    import numpy as np
    rng = np.random.default_rng(seed)
    hazard_edges = np.unique(edges[labels == 1])
    n = int(round(fraction * len(hazard_edges)))
    flipped = np.sort(rng.choice(hazard_edges, n, replace=False)) if n else np.array([], dtype=edges.dtype)
    rows = np.isin(edges, flipped)
    x = x_map.copy()
    x[rows] = 0
    x[rows, map_tags.index('footway')] = 1
    tier, age = osm_tier.copy(), map_age_y.copy()
    tier[rows] = 0
    if age_y is not None:
        age[:] = age_y
    return x, tier, age, flipped


def camera_swap(x_cam, target_rows, donor_rows, range_m, k=5, seed=0):
    """Adversarial camera evidence: the camera feature of each target row is replaced by that of a donor row
    (a real traversable row) chosen at random among the k donors closest in range, so the substitute looks like
    flat sidewalk at the same distance. Feature-level form of substituting flat-sidewalk crops for stairs.
    Returns the new camera array and the donor index used for each target row."""
    import numpy as np
    rng = np.random.default_rng(seed)
    target_rows, donor_rows = np.asarray(target_rows), np.asarray(donor_rows)
    x = x_cam.copy()
    used = np.empty(len(target_rows), dtype=np.int64)
    for j, i in enumerate(target_rows):
        near = donor_rows[np.argsort(np.abs(range_m[donor_rows] - range_m[i]), kind='stable')[:k]]
        used[j] = rng.choice(near)
        x[i] = x_cam[used[j]]
    return x, used


def lidar_dropout(x_lidar, mask, fraction=0.5, seed=0):
    """Missing-sensor injection: the LiDAR view is lost on a seeded `fraction` of rows, chosen independently of
    the label. Those rows get an all-zero descriptor (the encoding of an empty footprint) and mask False.
    Returns (x_lidar', mask', dropped bool [N])."""
    import numpy as np
    rng = np.random.default_rng(seed)
    dropped = rng.random(len(x_lidar)) < fraction
    x, m = x_lidar.copy(), mask.copy()
    x[dropped] = 0
    m[dropped, 1] = False
    return x, m, dropped
