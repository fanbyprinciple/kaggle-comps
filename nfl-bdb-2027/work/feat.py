"""One definition of a route break, applied identically to Combine drills and NFL routes (10 Hz)."""
import numpy as np

def smooth(v, k=3):
    if len(v) < k: return v.astype(float)
    pad = np.pad(v.astype(float), (k//2, k//2), mode='edge')
    return np.convolve(pad, np.ones(k)/k, mode='valid')

def break_metrics(x, y, s, min_turn=35.0):
    """x, y in yards, s in yd/s, one rep ordered in time (0.1 s frames).
    The cut is the frame with the largest heading change over +-0.3 s, among frames moving > 2 yd/s,
    and it must turn at least `min_turn` degrees over +-0.5 s. Returns None if there is no cut."""
    n = len(x)
    if n < 15: return None
    xs, ys, ss = smooth(x), smooth(y), smooth(s)
    vx, vy = np.gradient(xs), np.gradient(ys)
    hd = np.degrees(np.unwrap(np.arctan2(vy, vx)))
    turn3 = np.full(n, 0.0); turn5 = np.full(n, 0.0)
    turn3[3:-3] = np.abs(hd[6:] - hd[:-6]); turn5[5:-5] = np.abs(hd[10:] - hd[:-10])
    ok = (ss > 2.0) & (turn5 >= min_turn)
    ok[:6] = False                                    # need 0.6 s of approach
    if not ok.any(): return None
    c = int(np.argmax(np.where(ok, turn3, -1)))
    entry = ss[max(c-6, 0):max(c-2, 1)].mean()        # 0.6 to 0.2 s before the cut
    win = ss[max(c-5, 0):min(c+6, n)]
    vmin = win.min(); imin = max(c-5, 0) + int(win.argmin())
    after = ss[imin:min(imin+11, n)]
    if entry < 2.5 or len(after) < 6: return None
    return dict(entry_speed=entry, retention=vmin/entry, reaccel=(after.max()-vmin)/((len(after)-1)/10),
                turn_deg=float(turn5[c]), cut_frame=c)

def stop_metrics(s):
    """Stop routes (curl / hitch / comeback): braking time from 90% of peak speed to below 1.5 yd/s."""
    ss = smooth(s)
    if len(ss) < 15: return None
    pk = int(np.argmax(ss[:max(len(ss)-3, 1)]))
    if ss[pk] < 4.0: return None
    after = np.flatnonzero(ss[pk:] < 1.5)
    if not len(after): return None
    stop = pk + int(after[0])
    pre = np.flatnonzero(ss[:stop] >= 0.9*ss[pk])
    t90 = int(pre[-1]) if len(pre) else pk
    return dict(peak_speed=float(ss[pk]), brake_time=(stop-t90)/10, brake_decel=(0.9*ss[pk]-1.5)/max((stop-t90)/10, .1))
