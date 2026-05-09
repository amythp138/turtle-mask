"""Phase 4: modular turtle script — variable pensize + Z-order for portrait / body pipelines."""

from __future__ import annotations

from pathlib import Path

PEN_BODY_SILHOUETTE = 2
PEN_POSE = 2


def compile_sketch_script(
    shading_paths: list[list[tuple[float, float]]],
    silhouette_strokes: list[tuple[int, list[tuple[float, float]]]],
    detail_strokes: list[tuple[int, list[tuple[float, float]]]],
    *,
    body_outline_paths: list[list[tuple[float, float]]] | None = None,
    pose_skeleton_paths: list[list[tuple[float, float]]] | None = None,
) -> str:
    """
    Z-order (natural sketch):

    1. Body silhouette + pose skeleton (when provided — semantic segmentation / BlazePose).
    2. Bold strokes (face silhouette, hair contours).
    3. Fine facial detail.
    4. Tonal shading last (shadow masses over structure).

    HQ landmark-only: pass empty ``body_outline_paths`` / ``pose_skeleton_paths``.
    """
    body_outline_paths = body_outline_paths or []
    pose_skeleton_paths = pose_skeleton_paths or []

    header = '''"""Auto-generated sketch (body optional → face structure → shading)."""
import math
import turtle


def stroke_speed(t, dist):
    if dist > 90.0:
        t.speed(0)
    elif dist > 28.0:
        t.speed(9)
    else:
        t.speed(4)


def polyline(t, points, width):
    if len(points) < 2:
        return
    t.pensize(width)
    x0, y0 = points[0]
    t.penup()
    t.goto(x0, y0)
    t.pendown()
    px, py = x0, y0
    for x, y in points[1:]:
        stroke_speed(t, math.hypot(x - px, y - py))
        t.goto(x, y)
        px, py = x, y


'''

    body: list[str] = []

    body.append(f"def draw_body_outline(t):\n")
    body.append('    """Full-body outer contour from segmentation mask."""\n')
    if body_outline_paths:
        for path in body_outline_paths:
            if len(path) < 2:
                continue
            body.append(f"    polyline(t, {repr(path)}, {PEN_BODY_SILHOUETTE})\n")
    else:
        body.append("    pass\n")

    body.append("\n\ndef draw_pose_skeleton(t):\n")
    body.append('    """BlazePose 33-landmark connectivity (arms, legs, torso)."""\n')
    if pose_skeleton_paths:
        for path in pose_skeleton_paths:
            if len(path) < 2:
                continue
            body.append(f"    polyline(t, {repr(path)}, {PEN_POSE})\n")
    else:
        body.append("    pass\n")

    body.append("\n\ndef draw_silhouette(t):\n")
    body.append('    """Face silhouette, brows, long hair segments."""\n')
    for pw, path in silhouette_strokes:
        if len(path) < 2:
            continue
        body.append(f"    polyline(t, {repr(path)}, {pw})\n")

    body.append("\n\ndef draw_fine_details(t):\n")
    body.append('    """Eyes, nose, inner lips, short strokes."""\n')
    for pw, path in detail_strokes:
        if len(path) < 2:
            continue
        body.append(f"    polyline(t, {repr(path)}, {pw})\n")

    body.append("\n\ndef apply_shading(t):\n")
    body.append('    """Cross-hatch / tonal shading (fine pen)."""\n')
    body.append("    w = 1\n")
    for path in shading_paths:
        if len(path) < 2:
            continue
        body.append(f"    polyline(t, {repr(path)}, w)\n")

    body.append(
        "\n\ndef main():\n"
        "    t = turtle.Turtle()\n"
        "    t.speed(0)\n"
        "    draw_body_outline(t)\n"
        "    draw_pose_skeleton(t)\n"
        "    draw_silhouette(t)\n"
        "    draw_fine_details(t)\n"
        "    apply_shading(t)\n"
        "    turtle.done()\n\n\n"
        'if __name__ == "__main__":\n'
        "    main()\n"
    )

    return header + "".join(body)


def write_hq_script(
    shading_paths: list[list[tuple[float, float]]],
    silhouette_strokes: list[tuple[int, list[tuple[float, float]]]],
    detail_strokes: list[tuple[int, list[tuple[float, float]]]],
    output_path: str | Path,
    *,
    body_outline_paths: list[list[tuple[float, float]]] | None = None,
    pose_skeleton_paths: list[list[tuple[float, float]]] | None = None,
) -> Path:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        compile_sketch_script(
            shading_paths,
            silhouette_strokes,
            detail_strokes,
            body_outline_paths=body_outline_paths,
            pose_skeleton_paths=pose_skeleton_paths,
        ),
        encoding="utf-8",
    )
    return out
