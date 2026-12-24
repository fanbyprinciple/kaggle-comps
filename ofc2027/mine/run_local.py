import matplotlib; matplotlib.use("Agg")
import hashlib
import json
import resource
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

started = perf_counter()
INPUT = Path('/home/debian/codeplay/kaggle-comps/ofc2027/data/Competition_Data')
WORK = Path('/home/debian/codeplay/kaggle-comps/ofc2027/mine/out2')
SECOND = 1_000_000
PURGE = 120 * SECOND
PERIODS = range(60, 151, 2)
C = 0.25
SHRINK = 0.5
SEED = 42
COLUMNS = ['p_das', 'p_pm1000', 'p_coherent', 'p_fusion']


def unique(name):
    paths = list(INPUT.rglob(name))
    if len(paths) != 1:
        raise ValueError(f'Expected one {name}, found {len(paths)}')
    return paths[0]


def history(series, rate, seconds):
    # Each split has 59 seconds of pre-query context plus the first query second.
    ends = np.arange(60*rate-1, len(series), rate)
    index = ends[:, None] - np.arange(seconds*rate)
    assert index.min() >= 0 and seconds <= 60
    return series[index]


root = unique('train_query_labels.csv').parent.parent
splits = ['train', 'public_test', 'private_test']
grids = {}
for name in splits:
    frame = pd.read_csv(root/name/'query_index.csv', dtype={'query_id': str})
    grids[name] = frame.sort_values('query_time_us').reset_index(drop=True)
    assert frame.query_id.is_unique and np.all(np.diff(grids[name].query_time_us) == SECOND)

target = pd.read_csv(root/'train'/'train_query_labels.csv', dtype={'query_id': str})
target = target.set_index('query_id', verify_integrity=True).loc[grids['train'].query_id]
np.testing.assert_array_equal(target.query_time_us, grids['train'].query_time_us)
y = target.p_vehicle.to_numpy(dtype=int)
sample = pd.read_csv(root/'sample_submission.csv', dtype={'query_id': str})
assert list(sample.columns) == ['query_id', *COLUMNS]
assert [len(grids[s]) for s in splits] == [840, 673, 437] and y.sum() == 42
print(f'{len(y)} training queries   |   {y.sum()} positive seconds   |   {len(sample):,} test queries')

DECODER = 'rms_rad = rms_floor_rad * expm1((uint16_pixel - 1) * log1p(rms_max_rad/rms_floor_rad) / 65534)'


def load_chunk(path, bands):
    meta = json.loads(path.read_text())
    if meta['rms_pixel_decoder'] != DECODER or meta['bit_depth'] != 16 or meta['invalid_pixel_code'] != 0:
        raise ValueError(f'Unknown RMS encoding in {path.parent.name}')
    edges = np.asarray(meta['column_edges_us'], dtype='int64')
    counts = np.asarray(meta['column_native_sample_counts'], dtype='int64')
    first = np.asarray(meta['column_first_native_us'], dtype=float)
    last = np.asarray(meta['column_last_native_us'], dtype=float)
    distance = np.asarray(meta['location_row_m'])
    width = meta['width']
    if not (edges.size == width + 1 and counts.size == first.size == last.size == width
            and np.all(np.diff(edges) > 0) and edges[0] == meta['image_time_start_us']
            and edges[-1] == meta['image_time_stop_us_exclusive'] and np.all(counts >= 0)):
        raise ValueError(f'Inconsistent column boundaries in {path.parent.name}')
    present = counts > 0
    native_inside = (edges[:-1] <= first) & (first <= last) & (last < edges[1:])
    if np.any(present & ~native_inside):
        raise ValueError(f'Native sample outside its bin in {path.parent.name}')
    with Image.open(path.parent / meta['images']['phase_rms']['filename']) as image:
        pixels = np.asarray(image)
    if (pixels.shape != (len(distance), width) or len(distance) != meta['height']
            or pixels.dtype.kind not in 'ui' or pixels.itemsize < 2
            or pixels.min() < 0 or pixels.max() > 65535):
        raise ValueError(f'Unexpected RMS image in {path.parent.name}')
    valid = pixels != meta['invalid_pixel_code']
    loci = valid.sum(axis=0)
    if not np.array_equal(loci, meta['column_valid_locus_counts']):
        raise ValueError(f'PNG validity and metadata coverage disagree in {path.parent.name}')

    # A lookup table decodes each PNG value to squared RMS in rad^2.
    floor = meta['rms_floor_rad']
    scale = np.log1p(meta['rms_max_rad'] / floor) / 65534
    energy_lut = (floor * np.expm1((np.arange(65536) - 1) * scale)) ** 2
    energy_lut[0] = 0
    band_energy = []
    for lower, upper in bands:
        rows = (distance >= lower) & (distance < upper)
        if not rows.any():
            raise ValueError(f'Empty distance band {lower}–{upper} m')
        valid_loci = valid[rows].sum(axis=0)
        band_energy.append(np.divide(energy_lut[pixels[rows]].sum(axis=0), valid_loci,
                                     out=np.full(width, np.nan), where=valid_loci > 0))
    keep = present & (loci > 0)
    return edges[:-1][keep], edges[1:][keep], counts[keep], np.column_stack(band_energy)[keep]

edges = np.arange(250, 1001, 10)


def load_bins(split, bands):
    chunks = [load_chunk(path, bands) for path in sorted((split / 'DAS').glob('UTC_*/metadata.json'))]
    if not chunks:
        raise ValueError(f'No DAS metadata in {split.name}')
    left, right, counts, energies = [np.concatenate(values) for values in zip(*chunks)]
    # Take the earliest available bin first. Reject overlaps, including duplicates.
    order = np.lexsort((np.arange(len(left)), left, right))
    retained = []
    for index in order:
        if not retained or left[index] >= right[retained[-1]]:
            retained.append(index)
    assert retained and np.all(left[retained][1:] >= right[retained][:-1])
    return left[retained], right[retained], counts[retained], energies[retained]


def window_bounds(left, right, start, end):
    # For [left, right) acquisition, availability begins at right.
    lo = np.searchsorted(left, start, side='left')
    hi = np.searchsorted(right, end, side='right')
    return lo, hi


def das_grid(split, times):
    left, right, counts, energy = load_bins(split, list(zip(edges[:-1], edges[1:])))
    # Keep only complete bins in each 250 ms interval. Weight by native sample count.
    ends = np.arange(times[0]-60*SECOND+250000, times[-1]+1, 250000)
    log_energy = []
    for end in ends:
        lo, hi = window_bounds(left, right, end-250000, end)
        assert (left[lo:hi] >= end-250000).all() and (right[lo:hi] <= end).all()
        weights = counts[lo:hi, None]
        denominator = (np.isfinite(energy[lo:hi])*weights).sum(axis=0)
        mean = np.divide(np.nansum(energy[lo:hi]*weights, axis=0), denominator,
                         out=np.full(len(edges)-1, np.nan), where=denominator > 0)
        log_energy.append(np.log(np.maximum(mean, 1e-12)))
    idx = np.searchsorted(ends, times)
    assert np.array_equal(ends[idx], times)
    return np.asarray(log_energy, dtype=np.float32)

def acoustic_history(split, times):
    grid = das_grid(split, times)
    h = history(grid, 4, 60)
    s = h.reshape(len(h), 60, 4, -1).mean(axis=2)
    background = np.median(s[:, 15:], axis=1, keepdims=True)
    relative = s[:, :12] - background
    contrast = relative - np.median(relative, axis=2, keepdims=True)
    return dict(contrast=contrast, recent=s[:, :12])


def locate(data, y, fit):
    early = data['contrast'][fit, :4, 5:45]
    excess = early[y[fit] == 1].mean(axis=0) - early.mean(axis=0)
    effect = excess / np.maximum(early.std(axis=0), 1e-6)
    lag, loc = np.unravel_index(effect.argmax(), effect.shape)
    return int(lag), int(loc+5), effect


def das_score(data, y, fit, val, loc):
    signal = data['contrast']
    bands = np.clip(loc+np.arange(-6, 10), 0, signal.shape[2]-1)
    patch = signal[:, :8, bands]
    raw = data['recent'][:, :8, bands]
    changes = np.diff(raw, axis=1)
    spatial = np.diff(patch, axis=2)
    x = np.column_stack([a.reshape(len(a), -1) for a in (raw, changes, spatial)])
    z = (x-x[fit].mean(axis=0))/np.maximum(x[fit].std(axis=0), 1e-7)
    z = np.clip(z, -4, 4)
    model = LogisticRegression(C=0.0025, max_iter=500, random_state=SEED)
    return model.fit(z[fit], y[fit]).decision_function(z[val])

def waterfall(split, positives, before=30, after=15, step=5):
    rights, rows = [], []
    for path in sorted((split/'DAS').glob('UTC_*/metadata.json')):
        meta = json.loads(path.read_text())
        dist = np.asarray(meta['location_row_m'])
        with Image.open(path.parent/meta['images']['phase_rms']['filename']) as im:
            px = np.asarray(im).astype(float)
        scale = np.log1p(meta['rms_max_rad']/meta['rms_floor_rad'])/65534
        r = np.log(meta['rms_floor_rad']*np.expm1((px-1)*scale)+1e-6); r[px == 0] = np.nan
        rights.append(np.asarray(meta['column_edges_us'][1:])); rows.append(r.T)
    R = np.concatenate(rights); E = np.concatenate(rows); o = np.argsort(R); R, E = R[o], E[o]
    bins = np.arange(250, 1000, 5); bi = np.digitize(dist, bins)-1
    Eb = np.stack([np.nanmean(E[:, bi == k], 1) for k in range(len(bins))], 1)
    Eb -= np.nanmedian(Eb, 0)
    off = np.arange(-before*20, after*20)
    stack = [Eb[i+off] for i in np.searchsorted(R, positives, 'right') if i+off[0] >= 0 and i+off[-1] < len(R)]
    A = np.nanmean(stack, 0); A = A.reshape(-1, step, A.shape[1]).mean(1)
    return A, bins, off/20

A, wbins, woff = waterfall(root/'train', grids['train'].query_time_us.to_numpy()[y == 1])
fig, ax = plt.subplots(figsize=(11, 4.2), layout='constrained')
ax.imshow(A.T, aspect='auto', cmap='magma', extent=(woff[0], woff[-1], wbins[-1], wbins[0]),
          vmin=np.nanpercentile(A, 5), vmax=np.nanpercentile(A, 99.5))
ax.axvline(0, color='#00C2BA', lw=1.5)
ax.axvspan(woff[0], 0, color='white', alpha=0.04)
ax.set(xlabel='Seconds relative to labelled vehicle second', ylabel='Distance along fibre (m)')
ax.set_title('Event-triggered DAS energy   /   history (left of the line) is all a causal model may use', loc='left', weight='bold')
plt.close("all")


def unit_vectors(frame, prefix):
    raw = frame[[prefix+str(i) for i in (1, 2, 3)]].to_numpy(dtype=float)
    return raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), 1e-12)


def polarimeter(split, times):
    frame = pd.concat([pd.read_csv(p) for p in sorted((split/'PM1000').glob('RUN_*/C*/PM1000_*.csv'))])
    for field in ['valid_sample', 'valid_stokes', 'valid_dop', 'valid_power']:
        frame = frame[frame[field].astype(str).str.lower().isin(['true', '1', '1.0'])]
    frame = frame.sort_values('timestamp_epoch_us')
    stamp = frame.timestamp_epoch_us.to_numpy(np.int64)
    vector = unit_vectors(frame, 'S')
    aux = frame[['DOP', 'power_uw']].to_numpy(dtype=float)
    signals = []
    for end in np.arange(times[0]-60*SECOND+500000, times[-1]+1, 500000):
        start = np.searchsorted(stamp, end-500000)
        stop = np.searchsorted(stamp, end, side='right')
        vec = vector[start:stop]
        gaps = np.diff(stamp[start:stop])
        good = (gaps > 0) & (gaps <= 150000)
        if good.sum() < 4:
            signals.append([np.nan]*6)
            continue
        delta = np.linalg.norm(np.diff(vec, axis=0)[good], axis=1)
        spread = np.linalg.norm(vec-vec.mean(axis=0), axis=1)
        stats = aux[start:stop]
        signals.append([delta.mean(), delta.max(), spread.mean(), np.linalg.norm(vec[-1]-vec[0]),
                        *stats.std(axis=0)])
    return np.asarray(signals)


def coherent(split, times):
    frame = pd.read_csv(split/'Coherent receiver'/'stokes.csv')
    frame = frame[frame.quality_status.eq('ok')].sort_values('capture_end_upper_unix_us')
    start = frame.capture_start_lower_unix_us.to_numpy()
    end = frame.capture_end_upper_unix_us.to_numpy()
    vectors = [unit_vectors(frame, p) for p in ['p0_s', 'p1_s']]
    values = frame[['p0_spread_deg', 'p1_spread_deg', 'p0_evm', 'p1_evm']].to_numpy()
    signals = []
    for t in np.arange(times[0]-59*SECOND, times[-1]+1, SECOND):
        indices = np.flatnonzero((end <= t) & (start >= t-10*SECOND))
        if len(indices) < 2 or t-end[indices[-1]] > 3*SECOND:
            signals.append([np.nan]*8)
            continue
        a, b = indices[-2:]
        motion = [np.linalg.norm(v[b]-v[a]) for v in vectors]
        signals.append([*motion, *values[b], np.linalg.norm(vectors[0][b]-vectors[1][b]),
                        np.mean(motion)])
    return np.asarray(signals)

RATE = 40
N = 4*RATE
GRID = np.arange(-N+1, 1)*(SECOND//RATE)
BANDS = [(0.5, 2), (2, 5), (5, 10), (10, 16)]
FREQ = np.fft.rfftfreq(N, 1/RATE)
TAPER = np.hanning(N)[:, None]


def pm_stream(folder):
    return read_pm_files(sorted(folder.glob('RUN_*/C*/PM1000_*.csv')))


def read_pm_files(files):
    fields = ['S1', 'S2', 'S3', 'DOP', 'power_uw']
    flags = ['valid_sample', 'valid_stokes', 'valid_dop', 'valid_power']
    time = 'timestamp_epoch_us'
    frame = pd.concat([pd.read_csv(p, usecols=[time, *fields, *flags]) for p in files], ignore_index=True)
    for flag in flags:
        frame = frame[frame[flag].astype(str).str.lower().isin(['true', '1', '1.0'])]
    frame = frame.dropna(subset=[time, *fields]).sort_values(time).drop_duplicates(time)
    stamp = frame[time].to_numpy(dtype=np.int64)
    values = frame[fields].to_numpy(dtype=float)
    values[:, :3] /= np.maximum(np.linalg.norm(values[:, :3], axis=1, keepdims=True), 1e-12)
    return stamp, values


def spectra(stamp, values, ends):
    """Four seconds per FFT. Interpolate strictly inside each historical segment."""
    result = np.full((len(ends), 15), np.nan)
    for i, end in enumerate(ends):
        start = end - 4*SECOND
        lo = np.searchsorted(stamp, start)
        hi = np.searchsorted(stamp, end, side='right')
        t = stamp[lo:hi]
        if len(t) < 100:
            continue
        assert start <= t[0] <= t[-1] <= end
        gap = max(t[0]-start, end-t[-1], np.diff(t).max())
        if gap > 150000:
            continue
        x = np.column_stack([np.interp(GRID, t-end, v) for v in values[lo:hi].T])
        # Remove the local DC component before windowing. Combine the three axes as power.
        psd = np.abs(np.fft.rfft((x-x.mean(axis=0))*TAPER, axis=0))**2
        energy = np.column_stack([psd[:, :3].sum(axis=1), psd[:, 3:]])
        bands = [energy[(FREQ >= low) & (FREQ < high)].mean(axis=0) for low, high in BANDS]
        vec = x[:, :3]
        motion = [np.linalg.norm(vec[lag:]-vec[:-lag], axis=1).mean() for lag in (2, 8, 24)]
        result[i] = np.log(np.maximum(np.r_[np.asarray(bands).ravel(), motion], 1e-20))
    return result

def finite_mean(x, axis=1):
    n = np.isfinite(x).sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), n, out=np.full(n.shape, np.nan), where=n > 0)


def spectral_features(spec):
    # Segment end times are spaced by 1 s. Every row looks back at most 35 s.
    windows = spec[np.arange(31, len(spec))[:, None]-np.arange(32)]
    background = finite_mean(windows[:, 16:])
    return np.stack([finite_mean(windows[:, a:b])-background
                     for a, b in [(0, 2), (2, 5), (5, 9), (9, 15)]], axis=1)


def optical_history(split, times):
    stamp, values = pm_stream(split/'PM1000')
    ends = np.arange(times[0]-31*SECOND, times[-1]+1, SECOND)
    assert np.array_equal(ends[31:], times)
    spec = spectral_features(spectra(stamp, values, ends))

    pm = history(np.log(np.maximum(polarimeter(split, times), 1e-12)), 2, 40)
    coh = history(np.log(np.maximum(coherent(split, times), 1e-12)), 1, 40)
    a, b, c, d = [finite_mean(coh[:, i:j]) for i, j in [(0, 2), (2, 6), (6, 12), (12, 20)]]
    innovations = np.column_stack([a-b, b-c, c-d, a-d])

    # Align the two histories to one-second steps and subtract the 20–40 s reference.
    pm_shape = pm[:, :32].reshape(len(times), 16, 2, 6).mean(axis=2) - finite_mean(pm[:, 40:])[:, None]
    coh_shape = coh[:, :16] - finite_mean(coh[:, 20:])[:, None]
    return dict(spec=spec.reshape(len(times), -1), innovations=innovations,
                pm_shape=pm_shape.reshape(len(times), -1), coh_shape=coh_shape.reshape(len(times), -1))

def standardized(x, fit):
    centre = finite_mean(x[fit], axis=0)
    scale = np.sqrt(finite_mean((x[fit]-centre)**2, axis=0))
    return np.clip(np.nan_to_num((x-centre)/np.maximum(scale, 1e-7)), -4, 4)


def pm_score(x, y, fit, val, strength=0.15):
    z = standardized(x, fit)
    model = LogisticRegression(C=strength/z.shape[1], max_iter=500, random_state=SEED)
    return model.fit(z[fit], y[fit]).decision_function(z[val])


def coherent_score(x, y, fit, val, c=0.004):
    centre = np.nanmean(x[fit], axis=0)
    spread = np.nanstd(x[fit], axis=0)
    z = np.clip(np.nan_to_num((x-centre)/np.maximum(spread, 1e-8)), -4, 4)
    model = LogisticRegression(C=c, max_iter=500, random_state=SEED).fit(z[fit], y[fit])
    return model.decision_function(z[val])


def matched(x, y, fit, val):
    """Score normalized correlation with the event-minus-background template."""
    z = standardized(x, fit)
    train = z[fit]
    template = train[y[fit] == 1].mean(axis=0)-train[y[fit] == 0].mean(axis=0)
    norm = np.maximum(np.linalg.norm(z, axis=1)*np.linalg.norm(template), 1e-8)
    corr = (z @ template)/norm
    return standardized(corr[:, None], fit)[val, 0]

def extract(name):
    times = grids[name].query_time_us.to_numpy(dtype=np.int64)
    block = acoustic_history(root/name, times)
    block.update(optical_history(root/name, times))
    block.update(times=times, ids=grids[name].query_id.to_numpy(dtype=str))
    assert all(len(v) == len(times) for v in block.values())
    print(f'{name:14s}  {len(times):4d} queries processed')
    return block


blocks = [extract(name) for name in splits]
data = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
times, ids = data['times'], data['ids']
train = np.arange(len(y))
test = np.arange(len(y), len(times))
assert len(test) == len(sample) and set(ids[test]) == set(sample.query_id)

def phase(time, anchor, period, second_scale=0):
    angle = 2*np.pi*((time-anchor) % (period*SECOND))/(period*SECOND)
    columns = [np.sin(angle), np.cos(angle)]
    if second_scale:
        columns.extend([second_scale*np.sin(2*angle), second_scale*np.cos(2*angle)])
    return np.column_stack(columns)


def fit_prior(time, labels, periods=PERIODS, second_scale=0):
    anchor = int(time.min())
    best_loss = np.inf
    for period in periods:
        features = phase(time, anchor, period, second_scale)
        model = LogisticRegression(C=C, solver='lbfgs', max_iter=500, random_state=SEED).fit(features, labels)
        logits = model.decision_function(features)
        loss = float(np.sum(np.logaddexp(0, logits) - labels*logits) + np.sum(model.coef_**2)/(2*C))
        if loss < best_loss:
            best_loss = loss
            params = dict(period_s=period, anchor_us=anchor, intercept=float(model.intercept_[0]),
                          coefficients=model.coef_[0].tolist(), prevalence=float(labels.mean()))
            if second_scale:
                params['second_scale'] = second_scale
    return params


def offset(time, params):
    features = phase(time, params['anchor_us'], params['period_s'], params.get('second_scale', 0))
    logits = features @ params['coefficients'] + params['intercept']
    p = params['prevalence']
    return SHRINK * (logits - np.log(p/(1-p)))


def train_clock(fit):
    first = fit_prior(times[fit], y[fit])
    return fit_prior(times[fit], y[fit], [first['period_s']], second_scale=0.5)

lag, loc, effect = locate(data, y, train)
prior = train_clock(train)
period = prior['period_s']
phase_s = np.arange(period + 1)
odds = np.exp(offset(prior['anchor_us'] + SECOND*phase_s, prior))

ink, teal, coral = '#193550', '#007E79', '#CD5633'
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.5), layout='constrained',
                             gridspec_kw={'width_ratios': [1.35, 1]})
limit = np.abs(effect).max()
im = ax.imshow(effect, extent=(300, 700, 4, 0), cmap='RdBu_r', vmin=-limit, vmax=limit,
               aspect='auto', interpolation='nearest')
ax.scatter(edges[loc]+5, lag+0.5, s=150, facecolors='none', edgecolors=ink, linewidths=2)
ax.set(xlabel='Distance along fibre (m)', ylabel='Seconds before query', yticks=range(5))
ax.set_title(f'DAS   /   {edges[loc]}–{edges[loc+1]} m selected', loc='left', color=ink, weight='bold')
fig.colorbar(im, ax=ax, shrink=0.8, label='Excess (SD)')
bx.axhline(1, color=ink, lw=1, ls='--')
bx.fill_between(phase_s, 1, odds, color=teal, alpha=0.12)
bx.plot(phase_s, odds, color=teal, lw=2.5)
bx.set(xlabel='Seconds from cycle start', ylabel='Odds multiplier', xlim=(0, period))
bx.set_title(f'Traffic clock   /   {period} s', loc='left', color=ink, weight='bold')
bx.spines[['top', 'right']].set_visible(False)
plt.close("all")

import warnings
CYCLE_WEIGHT, CYCLE_HALF, HISTORY = 0.3, 5, 120
split_of = np.concatenate([[k]*len(grids[s]) for k, s in enumerate(splits)])
all_bands = list(zip(edges[:-1], edges[1:]))


def second_series(split):
    """Log energy per 10 m band for each whole second, using only bins inside (s-1 s, s]."""
    left, right, counts, energy = load_bins(root/split, all_bands)
    t = grids[split].query_time_us.to_numpy(dtype=np.int64)
    secs = np.arange(t[0]-HISTORY*SECOND, t[-1]+1, SECOND)
    out = np.full((len(secs), energy.shape[1]), np.nan)
    for i, s in enumerate(secs):
        lo, hi = window_bounds(left, right, s-SECOND, s)
        if hi > lo:
            assert right[lo:hi].max() <= s
            w = counts[lo:hi, None]; e = energy[lo:hi]
            den = (np.isfinite(e)*w).sum(axis=0)
            out[i] = np.log(np.maximum(np.divide(np.nansum(e*w, axis=0), den, out=np.full(e.shape[1], np.nan), where=den > 0), 1e-12))
    return secs, out


SERIES = {s: second_series(s) for s in splits}


def cycle_memory(loc, period, half=CYCLE_HALF):
    period = int(min(period, HISTORY-half-1))
    out = np.full(len(times), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for k, name in enumerate(splits):
            secs, ser = SERIES[name]
            band = np.nanmean(ser[:, max(loc-1, 0):loc+2] - np.nanmedian(ser[:, 5:45], axis=1, keepdims=True), axis=1)
            for i in np.flatnonzero(split_of == k):
                j = np.searchsorted(secs, times[i]); assert secs[j] == times[i]
                hist = band[j-HISTORY:j+1]                         # [t-120 s, t]
                if np.isfinite(hist).sum() < 60:
                    continue
                seg = band[j-period-half:j-period+half+1]-np.nanmedian(hist)
                assert j-period-half >= j-HISTORY
                if np.isfinite(seg).sum() >= 3:
                    out[i] = np.nanmean(seg)
    return out


def das_with_memory(fit, val, loc, period):
    s_fit = das_score(data, y, fit, fit, loc)
    s_val = das_score(data, y, fit, val, loc)
    m = cycle_memory(loc, period)
    mu, sd = np.nanmean(m[fit]), np.nanstd(m[fit])
    c = np.nan_to_num((m-mu)/sd)                      # missing -> fit-row mean
    return s_val + CYCLE_WEIGHT*s_fit.std()*c[val]


# Causality check: corrupting every DAS second after a query must not change its memory.
_name = 'public_test'; _secs, _ser = SERIES[_name]
_q = np.flatnonzero(split_of == 1)[300]
_before = cycle_memory(40, 96)[_q]
_saved = _ser.copy(); _ser[_secs > times[_q]] = 1e3
_after = cycle_memory(40, 96)[_q]; SERIES[_name][1][:] = _saved
assert np.isclose(_before, _after), (_before, _after)
print('cycle memory uses only [t-120 s, t]: OK')


def probability(logits):
    return np.exp(-np.logaddexp(0, -logits))


def predict(fit, val):
    assert fit.max() < len(y) and not np.intersect1d(fit, val).size
    clock = train_clock(fit)
    delta = offset(times[val], clock)
    lag, loc, _ = locate(data, y, fit)

    das_plain = das_score(data, y, fit, val, loc)
    das = das_with_memory(fit, val, loc, clock['period_s'])
    pm = pm_score(data['spec'], y, fit, val)
    coh = coherent_score(data['innovations'], y, fit, val)
    pm_match = matched(data['pm_shape'], y, fit, val)
    coh_match = matched(data['coh_shape'], y, fit, val)
    p = y[fit].mean()
    centre = np.log(p/(1-p)) + delta
    fusion = centre + 0.10*(pm_match + coh_match)

    # The original pipeline passed the coherent probability through a saved
    # score table. Preserve its logit round trip for CSV reproducibility.
    saved = probability(coh + delta)
    values = probability(np.column_stack([das + delta, pm + delta, np.log(saved/(1-saved)), fusion]))
    assert np.isfinite(values).all() and ((0 <= values) & (values <= 1)).all()
    audit = dict(period_s=clock['period_s'], band_start_m=int(edges[loc]), lag_s=lag,
                 das_plain_logits=das_plain+delta)
    return values, audit


def evaluate(y, values):
    scores = {c: float(average_precision_score(y, values[:,i])) for i,c in enumerate(COLUMNS)}
    scores['weighted'] = (scores['p_das'] + (scores['p_pm1000']+scores['p_coherent'])/2 + scores['p_fusion'])/3
    scores['fusion_gain'] = scores['p_fusion'] - max(scores['p_pm1000'], scores['p_coherent'])
    return scores

scores, selections, plain = {}, {}, {}
oof = np.empty((len(y), len(COLUMNS)))
for fold, val in enumerate(np.array_split(train, 3), 1):
    key = f'Fold {fold}'
    fit = train[(times[train] < times[val[0]] - PURGE) | (times[train] > times[val[-1]] + PURGE)]
    values, selections[key] = predict(fit, val)
    plain[key] = float(average_precision_score(y[val], selections[key].pop('das_plain_logits')))
    oof[val] = values
    scores[key] = evaluate(y[val], values)
scores['Pooled OOF'] = evaluate(y, oof)

rolling, rolling_plain = [], []
for origin in (300, 405, 510, 615):
    fit = train[:origin]
    val = train[origin+120:]
    assert times[val[0]] - times[fit[-1]] > PURGE
    values, selections[f'First {origin}'] = predict(fit, val)
    plain_roll = selections[f'First {origin}'].pop('das_plain_logits')
    if origin == 300:
        plain['Fixed'] = float(average_precision_score(y[val], plain_roll))
    rolling_plain.append(plain_roll[:105])
    if origin == 300:
        scores['Fixed'] = evaluate(y[val], values)
    rolling.append(values[:105])
scores['Rolling'] = evaluate(y[420:], np.vstack(rolling))
plain['Rolling'] = float(average_precision_score(y[420:], np.concatenate(rolling_plain)))

table = pd.DataFrame(scores).T
print(table.rename(columns=lambda c: c.removeprefix('p_')).round(5))
print(pd.DataFrame(selections).T)

ablation = pd.DataFrame({'p_das original': plain, 'p_das + memory': {k: scores[k]['p_das'] for k in plain}})
ablation['gain'] = ablation.iloc[:, 1]-ablation.iloc[:, 0]
print(ablation.round(4))

summary = table.loc[['Pooled OOF', 'Fixed', 'Rolling']]
single = summary[['p_pm1000', 'p_coherent']].max(axis=1)
fig, ax = plt.subplots(figsize=(9, 2.9), layout='constrained')
for i, (a, b) in enumerate(zip(single, summary.p_fusion)):
    ax.plot([a, b], [i, i], lw=4, color='#CCD8DF', zorder=1)
    ax.text(0.33, i, f'{b-a:+.4f}', color=teal if b > a else coral, va='center', weight='bold')
ax.scatter(single, range(3), s=77, color=ink, label='Stronger single optical model', zorder=2)
ax.scatter(summary.p_fusion, range(3), s=77, color=teal, marker='D', label='Fusion', zorder=3)
ax.set(yticks=range(3), yticklabels=summary.index, ylim=(2.6, -0.6), xlim=(0, 0.39),
       xticks=np.arange(0, 0.31, 0.05), xlabel='Average precision')
ax.spines[['top', 'left', 'right']].set_visible(False)
ax.tick_params(axis='y', length=0)
ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=2, frameon=False)
plt.close("all")

predictions, full_fit = predict(train, test)
full_fit.pop('das_plain_logits')
frame = pd.DataFrame(predictions, index=ids[test], columns=COLUMNS)
assert frame.index.is_unique and sample.query_id.is_unique
out = sample.copy()
out[COLUMNS] = frame.loc[sample.query_id].to_numpy()
assert out.query_id.equals(sample.query_id) and len(out) == 1110
assert np.isfinite(out[COLUMNS].to_numpy()).all() and out[COLUMNS].ge(0).all().all() and out[COLUMNS].le(1).all().all()

path = WORK/'submission.csv'
out.to_csv(path, index=False)
digest = hashlib.sha256(path.read_bytes()).hexdigest()
metrics = dict(seed=SEED, purge_s=PURGE//SECOND, scores=scores, selections=selections,
               full_fit=full_fit, rows=len(out), sha256=digest, bytes=path.stat().st_size,
               versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
               elapsed_s=round(perf_counter()-started, 2),
               peak_rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 1))
(WORK/'metrics.json').write_text(json.dumps(metrics, indent=2, allow_nan=False))
print(f'{path.name}   |   {len(out):,} rows   |   {len(COLUMNS)} scores per row')
print(f'SHA-256   {digest}')