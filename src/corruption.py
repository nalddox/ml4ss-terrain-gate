"""Deterministic missingness and corruption utilities (from ECE 532 A2).

Project injections: map_flip (stale map). Adversarial (stale map + flat-sidewalk crops) comes after the gate."""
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
