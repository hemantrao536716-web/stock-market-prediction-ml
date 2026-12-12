"""Combine model output, technical indicator context, and detected patterns."""


def build_hybrid_analysis(indicators, direction: str, confidence: float, patterns: list[dict],
                          model_name: str = "model") -> dict:
    """Return descriptive signals and a cautious summary, never Buy/Sell advice."""
    if direction not in {"Up", "Down"}:
        raise ValueError("Direction must be 'Up' or 'Down'.")
    if not 0 <= confidence <= 1:
        raise ValueError("Prediction confidence must be between 0 and 1.")
    latest = indicators.dropna(subset=["RSI", "MACD", "MACD_Signal", "SMA_20", "EMA_20"]).tail(1)
    if latest.empty:
        raise ValueError("No complete indicator row is available for hybrid analysis.")
    row = latest.iloc[0]
    close = float(row["Close"])
    signals = {
        "RSI (14)": "Oversold context" if row["RSI"] < 30 else "Overbought context" if row["RSI"] > 70 else "Neutral range",
        "MACD": "Positive momentum" if row["MACD"] >= row["MACD_Signal"] else "Negative momentum",
        "SMA (20)": "Close above SMA" if close > row["SMA_20"] else "Close below SMA",
        "EMA (20)": "Close above EMA" if close > row["EMA_20"] else "Close below EMA",
    }
    positive = sum(signals[key] in {"Positive momentum", "Close above SMA", "Close above EMA"} for key in signals)
    negative = sum(signals[key] in {"Negative momentum", "Close below SMA", "Close below EMA"} for key in signals)
    if positive > negative:
        alignment = f"Technical readings lean upward ({positive} upward versus {negative} downward readings)."
    elif negative > positive:
        alignment = f"Technical readings lean downward ({negative} downward versus {positive} upward readings)."
    else:
        alignment = "Technical readings are mixed or neutral."

    pattern_names = [pattern["name"] for pattern in patterns]
    if patterns:
        recent_patterns = sorted(patterns, key=lambda item: item["date"])[-5:]
        pattern_text = "; ".join(
            f"{item['name']} on {item['date']:%Y-%m-%d} near {item['price_level']:.2f}"
            for item in recent_patterns
        )
        if len(patterns) > len(recent_patterns):
            pattern_text += f"; plus {len(patterns) - len(recent_patterns)} earlier candidates in the table"
    else:
        pattern_text = "No chart patterns or repeated support/resistance levels met the configured rules."
    summary = (
        f"The {model_name} estimates {direction} for the next session with {confidence:.1%} class confidence. "
        f"{alignment} Detected formations: {pattern_text} "
        "These are descriptive model and chart signals; they do not guarantee future movement or imply a trade."
    )
    return {"direction": direction, "confidence": float(confidence), "indicator_signals": signals,
            "upward_readings": positive, "downward_readings": negative,
            "patterns": patterns, "pattern_names": pattern_names, "summary": summary}
