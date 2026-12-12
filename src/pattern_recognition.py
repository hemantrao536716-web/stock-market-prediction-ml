"""Rule-based, time-aware chart-pattern candidates from historical OHLC prices."""
from itertools import combinations

import numpy as np
import pandas as pd


def _ohlc_frame(data, as_of=None) -> pd.DataFrame:
    """Normalize input and optionally truncate it to an explicit information date."""
    if isinstance(data, pd.Series):
        close = pd.to_numeric(data, errors="coerce")
        frame = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}, index=data.index)
    elif isinstance(data, pd.DataFrame):
        if not {"High", "Low", "Close"}.issubset(data.columns):
            raise ValueError("Pattern detection needs historical High, Low, and Close columns.")
        frame = data.copy()
        if "Open" not in frame:
            frame["Open"] = frame["Close"]
        frame = frame[["Open", "High", "Low", "Close"]].apply(pd.to_numeric, errors="coerce")
    else:
        raise ValueError("Pattern input must be a pandas Series or DataFrame.")
    frame = frame.sort_index()
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        if isinstance(frame.index, pd.DatetimeIndex) and frame.index.tz is not None and cutoff.tzinfo is None:
            cutoff = cutoff.tz_localize(frame.index.tz)
        frame = frame.loc[frame.index <= cutoff]
    if frame.empty or not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Pattern OHLC prices must be non-empty and finite.")
    if (frame[["High", "Low", "Close"]] <= 0).any().any():
        raise ValueError("Pattern prices must be positive.")
    if (frame["High"] < frame["Low"]).any():
        raise ValueError("Each high must be greater than or equal to its low.")
    return frame


def _validate_settings(window: int, tolerance: float, min_separation: int,
                       max_separation: int, confirmation_threshold: float):
    if window < 1 or min_separation < 1 or max_separation < min_separation:
        raise ValueError("Swing window and separation settings must be positive and ordered.")
    if not 0 < tolerance < 1:
        raise ValueError("Price tolerance must be greater than 0 and less than 1.")
    if not 0 <= confirmation_threshold < 0.25:
        raise ValueError("Confirmation threshold must be between 0 and 0.25.")


def _pivots(values: np.ndarray, window: int, kind: str) -> list[int]:
    """Centered local extrema. A pivot is only knowable after `window` later bars."""
    if len(values) < 2 * window + 1:
        return []
    pivots = []
    for index in range(window, len(values) - window):
        surrounding = np.concatenate((values[index - window:index], values[index + 1:index + window + 1]))
        if kind == "high" and values[index] > surrounding.max():
            pivots.append(index)
        elif kind == "low" and values[index] < surrounding.min():
            pivots.append(index)
    return pivots


def _breakout_index(frame: pd.DataFrame, start: int, level: float,
                    direction: str, threshold: float) -> int | None:
    """Find a close beyond the neckline after the final swing has been confirmed."""
    close = frame["Close"].to_numpy(dtype=float)
    for index in range(start, len(close)):
        if direction == "down" and close[index] <= level * (1 - threshold):
            return index
        if direction == "up" and close[index] >= level * (1 + threshold):
            return index
    return None


def _record(frame: pd.DataFrame, name: str, formed_index: int, detection_index: int,
            level: float, status: str, validation: str, **extra) -> dict:
    return {
        "name": name,
        "date": frame.index[detection_index],
        "formed_date": frame.index[formed_index],
        "price_level": float(level),
        "status": status,
        "validation": validation,
        **extra,
    }


def _resolve_pair_candidates(records: list[dict]) -> list[dict]:
    """Choose one best pair per terminal swing, then suppress overlapping pairs."""
    by_second_swing = {}
    for item in records:
        key = (item["name"], item["_end_index"])
        rank = (item["_similarity_error"], -item["_neckline_depth"])
        if key not in by_second_swing or rank < by_second_swing[key][0]:
            by_second_swing[key] = (rank, item)
    ordered = sorted((pair[1] for pair in by_second_swing.values()),
                     key=lambda item: (item["_end_index"], item["_similarity_error"]))
    chosen, used_swings = [], set()
    for item in ordered:
        swings = {item["_start_index"], item["_end_index"]}
        if swings & used_swings:
            continue
        used_swings |= swings
        chosen.append(item)
    for item in chosen:
        for key in ("_start_index", "_end_index", "_similarity_error", "_neckline_depth"):
            item.pop(key, None)
    return sorted(chosen, key=lambda item: item["date"])


def detect_double_top(data, window: int = 2, tolerance: float = 0.025,
                      min_separation: int = 5, max_separation: int = 60,
                      min_neckline_depth: float = 0.05,
                      confirmation_threshold: float = 0.005, as_of=None) -> list[dict]:
    """Find twin swing highs with a required valley; confirm on a later neckline break."""
    _validate_settings(window, tolerance, min_separation, max_separation, confirmation_threshold)
    if not 0 < min_neckline_depth < 0.5:
        raise ValueError("Minimum neckline depth must be between 0 and 0.5.")
    frame = _ohlc_frame(data, as_of)
    highs, lows = frame["High"].to_numpy(float), frame["Low"].to_numpy(float)
    swings = _pivots(highs, window, "high")
    results = []
    for first, second in combinations(swings, 2):
        gap = second - first
        if gap > max_separation:
            break
        if gap < min_separation:
            continue
        peak_level = (highs[first] + highs[second]) / 2
        error = abs(highs[first] - highs[second]) / peak_level
        neckline = float(lows[first:second + 1].min())
        depth = (peak_level - neckline) / peak_level
        intervening_higher_peak = any(highs[pivot] > min(highs[first], highs[second]) * (1 + tolerance)
                                      for pivot in swings if first < pivot < second)
        if error > tolerance or depth < min_neckline_depth or intervening_higher_peak:
            continue
        swing_confirmation = second + window
        breakout = _breakout_index(frame, swing_confirmation + 1, neckline, "down", confirmation_threshold)
        status = "Confirmed" if breakout is not None else "Unconfirmed"
        detection_date = breakout if breakout is not None else swing_confirmation
        validation = ("Close broke below the intervening neckline after the second swing was confirmed."
                      if breakout is not None else
                      "Twin highs and neckline depth passed; waiting for a close below the neckline.")
        results.append(_record(frame, "Double Top", second, detection_date, peak_level,
                               status, validation, neckline=neckline,
                               start_date=frame.index[first], end_date=frame.index[second],
                               key_points=[
                                   {"date": frame.index[first], "price": float(highs[first]), "role": "First swing high"},
                                   {"date": frame.index[second], "price": float(highs[second]), "role": "Second swing high"},
                               ],
                               _start_index=first, _end_index=second,
                               _similarity_error=error, _neckline_depth=depth))
    return _resolve_pair_candidates(results)


def detect_double_bottom(data, window: int = 2, tolerance: float = 0.025,
                         min_separation: int = 5, max_separation: int = 60,
                         min_neckline_height: float = 0.05,
                         confirmation_threshold: float = 0.005, as_of=None) -> list[dict]:
    """Find twin swing lows with a required rally; confirm on a later neckline break."""
    _validate_settings(window, tolerance, min_separation, max_separation, confirmation_threshold)
    if not 0 < min_neckline_height < 0.5:
        raise ValueError("Minimum neckline height must be between 0 and 0.5.")
    frame = _ohlc_frame(data, as_of)
    lows, highs = frame["Low"].to_numpy(float), frame["High"].to_numpy(float)
    swings = _pivots(lows, window, "low")
    results = []
    for first, second in combinations(swings, 2):
        gap = second - first
        if gap > max_separation:
            break
        if gap < min_separation:
            continue
        trough_level = (lows[first] + lows[second]) / 2
        error = abs(lows[first] - lows[second]) / trough_level
        neckline = float(highs[first:second + 1].max())
        height = (neckline - trough_level) / trough_level
        intervening_lower_trough = any(lows[pivot] < max(lows[first], lows[second]) * (1 - tolerance)
                                       for pivot in swings if first < pivot < second)
        if error > tolerance or height < min_neckline_height or intervening_lower_trough:
            continue
        swing_confirmation = second + window
        breakout = _breakout_index(frame, swing_confirmation + 1, neckline, "up", confirmation_threshold)
        status = "Confirmed" if breakout is not None else "Unconfirmed"
        detection_date = breakout if breakout is not None else swing_confirmation
        validation = ("Close broke above the intervening neckline after the second swing was confirmed."
                      if breakout is not None else
                      "Twin lows and neckline height passed; waiting for a close above the neckline.")
        results.append(_record(frame, "Double Bottom", second, detection_date, trough_level,
                               status, validation, neckline=neckline,
                               start_date=frame.index[first], end_date=frame.index[second],
                               key_points=[
                                   {"date": frame.index[first], "price": float(lows[first]), "role": "First swing low"},
                                   {"date": frame.index[second], "price": float(lows[second]), "role": "Second swing low"},
                               ],
                               _start_index=first, _end_index=second,
                               _similarity_error=error, _neckline_depth=height))
    return _resolve_pair_candidates(results)


def _shoulder_patterns(data, inverse: bool, window: int, tolerance: float,
                       head_prominence: float, neckline_tolerance: float,
                       min_separation: int, max_separation: int,
                       confirmation_threshold: float, as_of=None) -> list[dict]:
    _validate_settings(window, tolerance, min_separation, max_separation, confirmation_threshold)
    if not 0 < head_prominence < 0.5 or not 0 < neckline_tolerance < 0.5:
        raise ValueError("Head prominence and neckline tolerance must be between 0 and 0.5.")
    frame = _ohlc_frame(data, as_of)
    pivots_values = frame["Low" if inverse else "High"].to_numpy(float)
    other_values = frame["High" if inverse else "Low"].to_numpy(float)
    swings = _pivots(pivots_values, window, "low" if inverse else "high")
    name = "Inverse Head and Shoulders" if inverse else "Head and Shoulders"
    results = []
    for left, head, right in zip(swings, swings[1:], swings[2:]):
        if (head - left < min_separation or right - head < min_separation
                or right - left > max_separation):
            continue
        shoulders = (pivots_values[left] + pivots_values[right]) / 2
        shoulder_error = abs(pivots_values[left] - pivots_values[right]) / shoulders
        if inverse:
            shaped_head = pivots_values[head] <= shoulders * (1 - head_prominence)
            first_neck, second_neck = other_values[left:head + 1].max(), other_values[head:right + 1].max()
            neckline = float((first_neck + second_neck) / 2)
        else:
            shaped_head = pivots_values[head] >= shoulders * (1 + head_prominence)
            first_neck, second_neck = other_values[left:head + 1].min(), other_values[head:right + 1].min()
            neckline = float((first_neck + second_neck) / 2)
        neck_error = abs(first_neck - second_neck) / ((first_neck + second_neck) / 2)
        if shoulder_error > tolerance or not shaped_head or neck_error > neckline_tolerance:
            continue
        swing_confirmation = right + window
        direction = "up" if inverse else "down"
        breakout = _breakout_index(frame, swing_confirmation + 1, neckline, direction, confirmation_threshold)
        status = "Confirmed" if breakout is not None else "Unconfirmed"
        detection_date = breakout if breakout is not None else swing_confirmation
        validation = (
            f"Three ordered swings, shoulder error {shoulder_error:.1%}, and neckline slope {neck_error:.1%} passed; "
            f"close broke the neckline {'above' if inverse else 'below'}."
            if breakout is not None else
            f"Three ordered swings, shoulder error {shoulder_error:.1%}, and neckline slope {neck_error:.1%} passed; "
            f"waiting for a close {'above' if inverse else 'below'} the neckline."
        )
        results.append(_record(frame, name, right, detection_date, neckline, status, validation,
                               neckline=neckline, head_level=float(pivots_values[head]),
                               start_date=frame.index[left], end_date=frame.index[right],
                               key_points=[
                                   {"date": frame.index[left], "price": float(pivots_values[left]), "role": "Left shoulder"},
                                   {"date": frame.index[head], "price": float(pivots_values[head]), "role": "Head"},
                                   {"date": frame.index[right], "price": float(pivots_values[right]), "role": "Right shoulder"},
                               ]))
    return _deduplicate(results)


def detect_head_and_shoulders(data, window: int = 2, tolerance: float = 0.06,
                              head_prominence: float = 0.05, neckline_tolerance: float = 0.12,
                              min_separation: int = 5, max_separation: int = 100,
                              confirmation_threshold: float = 0.005, as_of=None) -> list[dict]:
    """Detect the three swing highs, similar shoulders, level neckline, and break."""
    return _shoulder_patterns(data, False, window, tolerance, head_prominence,
                              neckline_tolerance, min_separation, max_separation,
                              confirmation_threshold, as_of)


def detect_inverse_head_and_shoulders(data, window: int = 2, tolerance: float = 0.06,
                                      head_prominence: float = 0.05, neckline_tolerance: float = 0.12,
                                      min_separation: int = 5, max_separation: int = 100,
                                      confirmation_threshold: float = 0.005, as_of=None) -> list[dict]:
    """Detect the inverse three-swing formation and confirm with an upside break."""
    return _shoulder_patterns(data, True, window, tolerance, head_prominence,
                              neckline_tolerance, min_separation, max_separation,
                              confirmation_threshold, as_of)


def _cluster_pivots(values, pivots, tolerance, min_separation):
    clusters = []
    for pivot in pivots:
        assigned = False
        near_existing_level = False
        for cluster in clusters:
            level = float(np.median([values[index] for index in cluster]))
            if abs(values[pivot] - level) / level <= tolerance:
                near_existing_level = True
                separated = all(abs(pivot - previous) >= min_separation for previous in cluster)
                if separated:
                    cluster.append(pivot)
                    assigned = True
                    break
        # A nearby pivot that is too close in time is treated as the same swing
        # neighborhood, not as a second price level. This prevents duplicate
        # support/resistance rows around one horizontal zone.
        if not assigned and not near_existing_level:
            clusters.append([pivot])
    return clusters


def _merge_nearby_level_clusters(values, clusters, tolerance, min_separation):
    """Merge clusters that describe the same price zone, preserving swing spacing."""
    groups = [sorted(set(cluster)) for cluster in clusters]
    changed = True
    while changed:
        changed = False
        groups.sort(key=lambda group: float(np.median([values[i] for i in group])))
        for left in range(len(groups)):
            left_level = float(np.median([values[i] for i in groups[left]]))
            for right in range(left + 1, len(groups)):
                right_level = float(np.median([values[i] for i in groups[right]]))
                if (right_level - left_level) / left_level <= tolerance:
                    groups[left].extend(groups.pop(right))
                    groups[left] = sorted(set(groups[left]))
                    changed = True
                    break
            if changed:
                break

    spaced_groups = []
    for group in groups:
        spaced = []
        for pivot in sorted(set(group)):
            if not spaced or pivot - spaced[-1] >= min_separation:
                spaced.append(pivot)
        if spaced:
            spaced_groups.append(spaced)
    return spaced_groups


def detect_support_resistance(data, window: int = 2, tolerance: float = 0.015,
                              min_touches: int = 3, min_separation: int = 5,
                              min_reaction: float = 0.015, reaction_lookahead: int = 15,
                              as_of=None) -> list[dict]:
    """Cluster separated swing levels and confirm only after repeated reactions.

    A support touch must be followed by a high at least ``min_reaction`` above its
    level; resistance requires an equivalent downward reaction. Only bars visible at
    ``as_of`` can confirm a touch.
    """
    _validate_settings(window, tolerance, min_separation, min_separation, 0.0)
    if min_touches < 2 or not 0 < min_reaction < 0.5 or reaction_lookahead < 1:
        raise ValueError("Touches, reaction size, and reaction lookahead must be positive.")
    frame = _ohlc_frame(data, as_of)
    high, low = frame["High"].to_numpy(float), frame["Low"].to_numpy(float)
    results = []
    for name, values, kind in (("Resistance", high, "high"), ("Support", low, "low")):
        swings = _pivots(values, window, kind)
        clusters = _cluster_pivots(values, swings, tolerance, min_separation)
        clusters = _merge_nearby_level_clusters(values, clusters, tolerance, min_separation)
        for cluster in clusters:
            if len(cluster) < min_touches:
                continue
            level = float(np.median([values[index] for index in cluster]))
            reacted = []
            reaction_ends = []
            for touch in cluster:
                end = min(touch + reaction_lookahead + 1, len(frame))
                future_move = high[touch + 1:end].max() if name == "Support" and end > touch + 1 else None
                if name == "Resistance" and end > touch + 1:
                    future_move = low[touch + 1:end].min()
                valid = (future_move is not None and future_move >= level * (1 + min_reaction)
                         if name == "Support" else
                         future_move is not None and future_move <= level * (1 - min_reaction))
                if valid:
                    reaction_index = touch + 1 + (int(np.argmax(high[touch + 1:end])) if name == "Support"
                                                  else int(np.argmin(low[touch + 1:end])))
                    reacted.append(touch)
                    reaction_ends.append(reaction_index)
            status = "Confirmed" if len(reacted) >= min_touches else "Unconfirmed"
            if status == "Confirmed":
                date_index = max(reaction_ends)
                reason = f"{len(reacted)} separated swing touches each had a {min_reaction:.1%} reaction."
            else:
                date_index = cluster[-1] + window
                reason = (f"{len(reacted)} of {len(cluster)} separated touches met the {min_reaction:.1%} "
                          f"reaction rule; {min_touches} are required.")
            date_index = min(date_index, len(frame) - 1)
            results.append(_record(frame, name, cluster[-1], date_index, level, status, reason,
                                   touches=len(cluster), validated_touches=len(reacted),
                                   start_date=frame.index[cluster[0]], end_date=frame.index[cluster[-1]],
                                   key_points=[{"date": frame.index[i], "price": float(values[i]),
                                                "role": f"{name} swing"} for i in cluster]))
    return _deduplicate(results)


def _deduplicate(records: list[dict]) -> list[dict]:
    """Collapse identical name/date/level records produced by overlapping pivots."""
    chosen = {}
    for item in records:
        key = (item["name"], item["date"], round(item["price_level"], 6))
        if key not in chosen or (item.get("status") == "Confirmed" and chosen[key].get("status") != "Confirmed"):
            chosen[key] = item
    return sorted(chosen.values(), key=lambda item: (item["date"], item["name"], item["price_level"]))


def detect_chart_patterns(data: pd.DataFrame, window: int = 2, tolerance: float = 0.025,
                          min_separation: int = 5, as_of=None) -> list[dict]:
    """Run all OHLC detectors with a shared adjustable swing/tolerance policy."""
    frame = _ohlc_frame(data, as_of)
    results = []
    results.extend(detect_double_top(frame, window=window, tolerance=tolerance,
                                     min_separation=min_separation))
    results.extend(detect_double_bottom(frame, window=window, tolerance=tolerance,
                                        min_separation=min_separation))
    results.extend(detect_head_and_shoulders(frame, window=window, tolerance=tolerance,
                                             min_separation=min_separation))
    results.extend(detect_inverse_head_and_shoulders(frame, window=window, tolerance=tolerance,
                                                      min_separation=min_separation))
    results.extend(detect_support_resistance(frame, window=window, tolerance=tolerance,
                                              min_separation=min_separation))
    return _deduplicate(results)


def detect_double_tops(prices: pd.Series, window: int = 3, tolerance: float = 0.03,
                       min_separation: int = 5, max_separation: int = 60) -> list[int]:
    """Backward-compatible helper returning second-swing positions (not dates)."""
    _validate_settings(window, tolerance, min_separation, max_separation, 0.0)
    frame = _ohlc_frame(prices)
    highs, lows = frame["High"].to_numpy(float), frame["Low"].to_numpy(float)
    swings = _pivots(highs, window, "high")
    selected = []
    for first, second in combinations(swings, 2):
        gap = second - first
        if gap > max_separation:
            break
        if gap < min_separation:
            continue
        mean_peak = (highs[first] + highs[second]) / 2
        depth = (mean_peak - lows[first:second + 1].min()) / mean_peak
        if abs(highs[first] - highs[second]) / mean_peak <= tolerance and depth >= 0.05:
            selected.append(second)
    return sorted(set(selected))
