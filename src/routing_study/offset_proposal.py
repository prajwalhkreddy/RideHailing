"""Read-only January coverage analysis. Never constructs labels or models."""
import zipfile
import numpy as np
import pandas as pd


def read_prefix(archive, member, count):
    """Read only a C-ordered NPY member's leading rows, not later price data."""
    with zipfile.ZipFile(archive) as z, z.open(member + '.npy') as f:
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            raise ValueError('Unsupported source array format')
        if fortran or dtype.hasobject or not shape or not 0 < count <= shape[0]:
            raise ValueError('Unsafe/non-prefix source array')
        prefix_shape = (count,) + shape[1:]
        size = int(np.prod(prefix_shape)) * dtype.itemsize
        payload = f.read(size)
        if len(payload) != size:
            raise ValueError('Truncated January source data')
        return np.frombuffer(payload, dtype=dtype).reshape(prefix_shape).copy()


def january_times(values):
    t = pd.DatetimeIndex([pd.Timestamp(str(v)) for v in values])
    if t.tz is None or t.hasnans or t.has_duplicates or not t.is_monotonic_increasing:
        raise ValueError('Unique ordered timezone-aware decisions required')
    local = t.tz_convert('America/New_York')
    if not ((local.year == 2026) & (local.month == 1)).all():
        raise ValueError('January-only selection boundary')
    return t.tz_convert('UTC')


def load_january(memory, bundle, declared_times, grid_ids):
    # NPZ members are lazy: y, utilities, pmin, masks and model states never read.
    with np.load(memory, allow_pickle=False) as z:
        origins, times = z['origins'], z['times']
    t = january_times(times)
    if list(times.astype(str)) != list(declared_times):
        raise ValueError('Frozen training-time identity mismatch')
    if origins.shape != (192, 1000) or origins.dtype.kind not in 'iu':
        raise ValueError('Original 192000 client-slot population required')
    if len(t) != 192 or not np.isin(origins, grid_ids).all():
        raise ValueError('Training grid/time identity mismatch')
    bt = january_times(read_prefix(bundle, 'times', 192))
    cut = pd.to_datetime(read_prefix(bundle, 'observation_cutoffs', 192), utc=True)
    if not t.equals(bt) or cut.hasnans or not (cut <= t).all():
        raise ValueError('Causal price prefix/time mismatch')
    # Read price payload only after proving these rows are the original January set.
    statistics = read_prefix(bundle, 'statistics', 192)
    finite = np.isfinite(statistics).all(axis=-1)
    missing = np.isnan(statistics).all(axis=-1)
    if statistics.shape != (192, len(grid_ids), 2):
        raise ValueError('Price grid population mismatch')
    if not (finite | missing).all() or (statistics[finite] < 0).any():
        raise ValueError('Invalid mean/population-SD pairs')
    return origins, t, cut, statistics


def unique_contexts(origins):
    """Sorted (slot, origin, multiplicity); no private client attributes."""
    if origins.ndim != 2 or origins.dtype.kind not in 'iu':
        raise ValueError('Integer slot/client origin matrix required')
    rows = []
    for slot, values in enumerate(origins):
        grids, counts = np.unique(values, return_counts=True)
        rows.extend((slot, int(g), int(n)) for g, n in zip(grids, counts))
    a = np.asarray(rows, dtype=np.int64)
    if a[:, 2].sum() != origins.size:
        raise ValueError('Population reconciliation failure')
    return a


def measure(geometry, contexts, statistics):
    """Score all numbered reference positions without choosing paths by price."""
    n = len(contexts)
    status = np.empty((n, 49), dtype=np.int8)
    supported = np.zeros((n, 49), dtype=bool)
    first_supported = np.zeros_like(supported)
    reasons = {'OUTSIDE_RASTER': 0, 'UNUSED_CELL': 1,
               'UNREACHABLE_WITHIN_HOP_LIMIT': 2, 'REACHABLE': 3}
    ids = geometry.topology.ids
    price_index = {g: i for i, g in enumerate(ids)}
    layouts = {(g, h): geometry.layout(g, h) for g in ids for h in (1, 2, 3)}
    all_valid = []
    finite = np.isfinite(statistics).all(axis=-1)
    for j, pair in enumerate(geometry.templates[3]):
        h = max(1, *map(abs, pair))
        all_valid.append(sum(layouts[g, h][j]['exists'] for g in ids))
        for i, (slot, origin, _) in enumerate(contexts):
            r = layouts[int(origin), h][j]
            status[i, j] = reasons[r['reason']]
            if r['reachable']:
                supported[i, j] = finite[slot, price_index[r['grid']]]
                first_supported[i, j] = supported[i, j] and finite[slot, price_index[r['next_grid']]]
    rows = []
    mult = contexts[:, 2]
    for j, (dr, dc) in enumerate(geometry.templates[3]):
        s, ok = status[:, j], supported[:, j]
        counts = [int((s == k).sum()) for k in range(4)]
        absent = counts[0] + counts[1]
        missing = int(((s == 3) & ~ok).sum())
        count = int(ok.sum())
        row = dict(reference_id=f'R{j+1:02d}', ring=max(abs(dr), abs(dc)),
                   dr=dr, dc=dc, chebyshev_radius=max(abs(dr),abs(dc)),
                   centre_distance_m=float(geometry.cell_size_m*np.hypot(dr, dc)),
                   all_spatial_origins=len(ids), all_spatial_valid_grid_count=all_valid[j],
                   all_spatial_valid_grid_rate=all_valid[j]/len(ids),
                   unique_source_contexts=n, source_client_slot_records=int(mult.sum()),
                   valid_grid_contexts=n-absent, valid_grid_coverage=(n-absent)/n,
                   reachable_contexts=counts[3], reachable_coverage=counts[3]/n,
                   causal_price_supported_contexts=count, causal_price_support_coverage=count/n,
                   outside_raster_contexts=counts[0], unused_cell_contexts=counts[1],
                   boundary_absent_contexts=absent, boundary_absent_rate=absent/n,
                   unreachable_valid_contexts=counts[2], unreachable_valid_rate=counts[2]/n,
                   missing_price_reachable_contexts=missing, missing_price_rate=missing/n,
                   missing_price_given_reachable_rate=missing/counts[3] if counts[3] else None,
                   first_hop_and_target_supported_contexts=int(first_supported[:,j].sum()),
                   client_slot_supported_records=int(mult[ok].sum()),
                   client_slot_support_coverage=float(mult[ok].sum()/mult.sum()))
        assert count+missing+sum(counts[:3]) == n
        rows.append(row)
    return rows, supported, first_supported, status


def choose(rows, candidates):
    if not candidates or len(set(candidates)) != len(candidates):
        raise ValueError('Unique explicit candidate IDs required')
    scores = {int(r['reference_id'][1:]): r['causal_price_supported_contexts'] for r in rows}
    if not set(candidates) <= scores.keys():
        raise ValueError('Missing candidate evidence')
    return min(candidates, key=lambda k: (-scores[k], k))


def proposal_arrays(plan, selected2, selected3, template):
    if selected2 not in plan['two_hop_remaining_candidate_ids'] or selected3 not in plan['three_hop_remaining_candidate_ids']:
        raise ValueError('Selected position outside predeclared candidates')
    ids = {1: plan['one_hop_ids']}
    ids[2] = ids[1] + plan['two_hop_fixed_ray_ids'] + [selected2]
    ids[3] = ids[2] + plan['three_hop_fixed_ray_ids'] + [selected3]
    for h, count in [(1, 9), (2, 18), (3, 27)]:
        if len(ids[h]) != count or len(set(ids[h])) != count:
            raise ValueError('Wrong count or duplicate proposal positions')
        if any(max(map(abs, template[k-1])) > h for k in ids[h]):
            raise ValueError('Proposed position outside radius')
    return ids
