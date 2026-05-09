"""Writer: emit turtle script from translated feature paths (encoder → translator output)."""

from __future__ import annotations

from pathlib import Path

# Human-readable drawing order: contour framing, brows, eyes, nose, mouth.
FEATURE_DRAW_ORDER: tuple[str, ...] = (
    "path_jawline",
    "path_left_eyebrow",
    "path_right_eyebrow",
    "path_lips_outer",
    "path_lips_inner",
    "path_left_eye",
    "path_right_eye",
    "path_nose_bridge",
    "path_nose_base",
    "path_nose_left_nostril",
    "path_nose_right_nostril",
)


def generate_feature_script(features: dict[str, list[list[tuple[float, float]]]]) -> str:
    """Build Python source with one commented block per facial feature."""
    lines = [
        '"""Auto-generated turtle portrait (MediaPipe landmarks → splines)."""',
        "import turtle",
        "",
        "t = turtle.Turtle()",
        "t.speed(0)",
        "",
    ]

    ordered = [k for k in FEATURE_DRAW_ORDER if k in features]
    ordered += [k for k in sorted(features.keys()) if k not in FEATURE_DRAW_ORDER]

    for key in ordered:
        paths = features[key]
        label = key.removeprefix("path_").replace("_", " ").title()
        lines.append(f"# --- {label} ---")
        for path in paths:
            if len(path) < 2:
                continue
            x0, y0 = path[0]
            lines.append("t.penup()")
            lines.append(f"t.goto({x0:.4f}, {y0:.4f})")
            lines.append("t.pendown()")
            for x, y in path[1:]:
                lines.append(f"t.goto({x:.4f}, {y:.4f})")
            lines.append("")

    lines.append("turtle.done()")
    lines.append("")
    return "\n".join(lines)


def write_feature_script(
    features: dict[str, list[list[tuple[float, float]]]],
    output_path: str | Path,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(generate_feature_script(features), encoding="utf-8")
    return out
