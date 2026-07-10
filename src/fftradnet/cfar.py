import numpy as np


def _local_maxima_1d(x: np.ndarray) -> np.ndarray:
    """
    Return indices of local maxima (>= neighbors) excluding endpoints.
    """
    if x.size < 3:
        return np.array([], dtype=int)
    m = (x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:])
    return (np.where(m)[0] + 1).astype(int)


def _nonmax_suppression(idxs: np.ndarray, scores: np.ndarray, min_sep: int) -> np.ndarray:
    """
    Keep strongest peaks with a minimum separation in index space.
    idxs: candidate indices
    scores: signal magnitude at those indices
    """
    idxs = np.asarray(idxs, dtype=int)
    if idxs.size == 0:
        return idxs
    if min_sep <= 0:
        return np.sort(idxs)

    scores = np.asarray(scores, dtype=np.float32)
    order = np.argsort(-scores)  # strongest first

    keep = []
    suppressed = np.zeros(idxs.size, dtype=bool)

    for k in order:
        if suppressed[k]:
            continue
        i = int(idxs[k])
        keep.append(i)

        # suppress all candidates within min_sep
        for j in range(idxs.size):
            if abs(int(idxs[j]) - i) <= min_sep:
                suppressed[j] = True

    keep = np.array(sorted(set(keep)), dtype=int)
    return keep


def cfar_1d(
    signal,
    guard: int = 2,
    train: int = 12,
    scale: float = 3.5,
    *,
    mode: str = "ca-median",
    min_peak_separation: int = 2,
    require_local_max: bool = True,
    min_snr_db: float | None = None,
):
    """
    1D CFAR detector with sensible peak logic.

    Parameters
    ----------
    signal : array-like
        1D signal (already in magnitude/log domain as you prefer).
        CFAR expects non-negative values.
    guard : int
        Guard cells on each side of CUT (cell-under-test).
    train : int
        Training cells on each side outside the guard region.
    scale : float
        Multiplicative threshold factor.
    mode : str
        Noise estimator:
        - "ca-mean": mean of training cells
        - "ca-median": median of training cells (robust)
        - "os-75": 75th percentile (order-statistics style, robust)
    min_peak_separation : int
        Merge peaks closer than this distance (keep strongest).
    require_local_max : bool
        Only output peaks that are local maxima.
    min_snr_db : float | None
        Optional additional check:
        20*log10(signal/threshold) must exceed this.

    Returns
    -------
    threshold : np.ndarray
        Per-bin CFAR threshold.
    peaks : np.ndarray
        Indices of detected peaks.
    """
    x = np.asarray(signal, dtype=np.float32).copy()
    n = int(x.size)
    threshold = np.zeros(n, dtype=np.float32)

    if n == 0:
        return threshold, np.array([], dtype=int)

    # CFAR assumes non-negative values
    x = np.maximum(x, 0.0)

    # Need full training windows around CUT
    left = int(guard + train)
    right = int(n - (guard + train) - 1)
    if right <= left:
        return threshold, np.array([], dtype=int)

    mode = (mode or "").strip().lower()
    if mode not in ("ca-mean", "ca-median", "os-75"):
        mode = "ca-median"

    eps = 1e-12

    # Compute thresholds on valid region
    for i in range(left, right + 1):
        a0 = i - guard - train
        a1 = i - guard
        b0 = i + guard + 1
        b1 = i + guard + train + 1

        train_cells = np.concatenate([x[a0:a1], x[b0:b1]])
        if train_cells.size < 4:
            threshold[i] = 0.0
            continue

        if mode == "ca-mean":
            noise = float(np.mean(train_cells))
        elif mode == "ca-median":
            noise = float(np.median(train_cells))
        else:  # "os-75"
            noise = float(np.percentile(train_cells, 75))

        threshold[i] = float(scale) * max(noise, 0.0)

    # Fill edges so plotting looks continuous (optional but nicer)
    threshold[:left] = threshold[left]
    threshold[right + 1:] = threshold[right]

    # Raw detections
    det_mask = x > threshold

    # Optional SNR check
    if min_snr_db is not None:
        thr = np.maximum(threshold, eps)
        snr_db = 20.0 * np.log10(np.maximum(x, eps) / thr)
        det_mask = det_mask & (snr_db >= float(min_snr_db))

    det_idxs = np.where(det_mask)[0].astype(int)

    if det_idxs.size == 0:
        return threshold, np.array([], dtype=int)

    # If required, keep only those that are local maxima
    if require_local_max:
        loc = _local_maxima_1d(x)
        if loc.size == 0:
            return threshold, np.array([], dtype=int)
        det_set = set(det_idxs.tolist())
        det_idxs = np.array([i for i in loc if i in det_set], dtype=int)

    if det_idxs.size == 0:
        return threshold, np.array([], dtype=int)

    # Non-max suppression to reduce clutter
    if min_peak_separation > 0 and det_idxs.size > 1:
        det_scores = x[det_idxs]
        det_idxs = _nonmax_suppression(det_idxs, det_scores, int(min_peak_separation))

    return threshold, det_idxs
