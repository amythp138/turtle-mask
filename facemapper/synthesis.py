"""Phase 3: emit a runnable turtle script from vector paths."""

from __future__ import annotations

from pathlib import Path


def generate_turtle_script(paths: list[list[tuple[float, float]]]) -> str:
    """Build Python source that draws each path with pen up/down semantics."""
    lines = [
        "import turtle",
        "",
        "t = turtle.Turtle()",
        "t.speed(0)",
        "",
    ]

    for path in paths:
        if not path:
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


def write_script(paths: list[list[tuple[float, float]]], output_path: str | Path) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(generate_turtle_script(paths), encoding="utf-8")
    return out
