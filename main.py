#!/usr/bin/env python3
"""CLI: photo → MediaPipe landmarks → turtle script (or legacy edge mode)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from facemapper.compiler import write_hq_script
from facemapper.curve_smooth import smooth_landmark_structure
from facemapper.face_edge_filter import (
    longest_feature_polyline,
    suppress_paths_inside_face_oval,
    suppress_tree_inside_face_oval,
)
from facemapper.encoder import EncoderParams, encode_landmarks_from_bgr, encode_landmarks_from_file, load_image_bgr
from facemapper.execution import run_generated_script
from facemapper.phase2_outlines import (
    OutlineParams,
    extract_contour_tree_paths,
    extract_contour_tree_paths_masked,
    extract_lsd_paths,
    extract_lsd_paths_masked,
)
from facemapper.phase3_shading import ShadingParams, extract_shading_paths, extract_shading_paths_masked
from facemapper.preprocessing import PreprocessParams, preprocess_from_file
from facemapper.synthesis import write_script
from facemapper.translator import TranslatorParams, translate_features, translate_hq_bundle
from facemapper.vectorization import VectorizeParams, contours_to_paths
from facemapper.pose_paths import extract_pose_skeleton_paths_norm
from facemapper.segmentation import SegmentationParams, compute_person_mask_and_silhouette
from facemapper.sketch_layers import build_sketch_strokes
from facemapper.writer import write_feature_script


_DEFAULT_FACE_NAMES: tuple[str, ...] = ("face.jpg", "face.png", "face.jpeg", "face.webp")


def resolve_image_path(arg_input: str) -> Path:
    """
    Resolve the input image. For the default ``face.jpg``, also try ``face.png``
    (and other common names) in the project root and ``facemapper/`` beside ``main.py``.
    """
    first = Path(arg_input).expanduser()
    if first.is_file():
        return first.resolve()

    if arg_input != "face.jpg":
        return first

    script_dir = Path(__file__).resolve().parent
    for name in _DEFAULT_FACE_NAMES:
        for base in (Path.cwd(), script_dir, script_dir / "facemapper"):
            candidate = base / name
            if candidate.is_file():
                return candidate.resolve()

    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compile an image to a turtle graphics script.")
    parser.add_argument(
        "input",
        nargs="?",
        default="face.jpg",
        help="Input image path (default: face.jpg; also auto-finds face.png etc. next to main.py)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output/drawing.py",
        help="Generated Python script path (default: output/drawing.py)",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run the generated script after writing it",
    )
    parser.add_argument(
        "--hq",
        action="store_true",
        help="Full pipeline: MediaPipe + stabilization, LSD+RDP outlines, RETR_TREE contours, luminance hatching, modular compiler.",
    )
    parser.add_argument(
        "--body",
        action="store_true",
        help="Semantic segmentation + pose skeleton + mask-gated edges; draws body outline → pose → face → shading.",
    )
    parser.add_argument(
        "--legacy-edges",
        action="store_true",
        help="Use OpenCV Canny + contours instead of MediaPipe landmarks (old pipeline).",
    )
    parser.add_argument("--canny-low", type=int, default=50)
    parser.add_argument("--canny-high", type=int, default=150)
    parser.add_argument("--min-area", type=float, default=30.0)
    parser.add_argument("--epsilon-ratio", type=float, default=0.002)
    parser.add_argument("--turtle-range", type=float, default=300.0, help="Half-width/-height of turtle canvas (default: 300)")
    parser.add_argument("--smoothing", type=float, default=0.0008, help="Spline smoothing factor")
    parser.add_argument("--samples", type=int, default=48, help="Points per contour after spline resampling")
    args = parser.parse_args(argv)

    image_path = resolve_image_path(args.input)
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Could not find image {args.input!r}. "
            "Put face.jpg or face.png next to main.py, or pass the path explicitly (e.g. face.png)."
        )

    if args.body:
        bgr = load_image_bgr(str(image_path))
        h, w = bgr.shape[:2]
        mask, contour_norm = compute_person_mask_and_silhouette(bgr, SegmentationParams())
        if contour_norm and len(contour_norm) >= 3:
            body_paths_norm: list[list[tuple[float, float]]] = [contour_norm]
        else:
            body_paths_norm = []
        pose_paths_norm = extract_pose_skeleton_paths_norm(bgr)

        raw = encode_landmarks_from_bgr(bgr, EncoderParams())
        if not raw:
            raise RuntimeError(
                "No face detected. Try another photo, or run without --body for edge-only mode."
            )
        raw = smooth_landmark_structure(raw, w, h)
        jaw_for_edge_mask = longest_feature_polyline(raw.get("path_jawline"))
        raw.pop("path_jawline", None)
        outline_params = OutlineParams()
        lsd_paths = extract_lsd_paths_masked(bgr, mask, outline_params)
        tree_paths = extract_contour_tree_paths_masked(bgr, mask, outline_params)
        lsd_paths = suppress_paths_inside_face_oval(lsd_paths, jaw_for_edge_mask, w, h)
        tree_paths = suppress_tree_inside_face_oval(tree_paths, jaw_for_edge_mask, w, h)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        shade_paths = extract_shading_paths_masked(gray, mask, w, h, ShadingParams())
        tparams = TranslatorParams(
            turtle_half_extent=args.turtle_range,
            smoothing=0.0,
            samples_per_segment=args.samples,
            stabilize_sigma=1.25,
        )
        struct, body_t, pose_t, lsd_t, tree_t, shade_t = translate_hq_bundle(
            raw,
            lsd_paths,
            tree_paths,
            shade_paths,
            tparams,
            body_outline_paths=body_paths_norm,
            pose_skeleton_paths=pose_paths_norm,
        )
        silhouette, fine = build_sketch_strokes(struct, lsd_t, tree_t)
        out_path = write_hq_script(
            shade_t,
            silhouette,
            fine,
            args.output,
            body_outline_paths=body_t if body_t else None,
            pose_skeleton_paths=pose_t if pose_t else None,
        )
        print(
            f"[body] Wrote script to {out_path} (mask ok={mask.any()}, "
            f"body_loop={len(body_paths_norm)}, pose_segs={len(pose_paths_norm)}, "
            f"shade={len(shade_t)})"
        )
    elif args.legacy_edges:
        pre = PreprocessParams(canny_low=args.canny_low, canny_high=args.canny_high)
        vec = VectorizeParams(min_contour_area=args.min_area, approx_epsilon_ratio=args.epsilon_ratio)
        binary, (w, h) = preprocess_from_file(str(image_path), pre)
        paths = contours_to_paths(binary, w, h, vec)
        out_path = write_script(paths, args.output)
        print(f"[legacy] Wrote {len(paths)} contour paths to {out_path}")
    elif args.hq:
        bgr = load_image_bgr(str(image_path))
        h, w = bgr.shape[:2]
        raw = encode_landmarks_from_bgr(bgr, EncoderParams())
        if not raw:
            raise RuntimeError(
                "No face detected in the image. Try a clearer front-facing photo, or use --legacy-edges."
            )
        raw = smooth_landmark_structure(raw, w, h)
        jaw_for_edge_mask = longest_feature_polyline(raw.get("path_jawline"))
        outline_params = OutlineParams()
        lsd_paths = extract_lsd_paths(bgr, outline_params)
        tree_paths = extract_contour_tree_paths(bgr, outline_params)
        lsd_paths = suppress_paths_inside_face_oval(lsd_paths, jaw_for_edge_mask, w, h)
        tree_paths = suppress_tree_inside_face_oval(tree_paths, jaw_for_edge_mask, w, h)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        shade_paths = extract_shading_paths(gray, w, h, ShadingParams())
        tparams = TranslatorParams(
            turtle_half_extent=args.turtle_range,
            smoothing=0.0,
            samples_per_segment=args.samples,
            stabilize_sigma=1.25,
        )
        struct, _body_e, _pose_e, lsd_t, tree_t, shade_t = translate_hq_bundle(
            raw, lsd_paths, tree_paths, shade_paths, tparams
        )
        silhouette, fine = build_sketch_strokes(struct, lsd_t, tree_t)
        out_path = write_hq_script(
            shade_t,
            silhouette,
            fine,
            args.output,
            body_outline_paths=None,
            pose_skeleton_paths=None,
        )
        print(
            f"[hq] Wrote sketch script to {out_path} "
            f"(features={len(struct)}, LSD={len(lsd_t)}, tree_levels={len(tree_t)}, "
            f"shade={len(shade_t)}, silhouette={len(silhouette)}, detail={len(fine)})"
        )
    else:
        raw, _size = encode_landmarks_from_file(str(image_path), EncoderParams())
        if not raw:
            raise RuntimeError(
                "No face detected in the image. Try a clearer front-facing photo, or use --legacy-edges."
            )
        translated = translate_features(
            raw,
            TranslatorParams(
                turtle_half_extent=args.turtle_range,
                smoothing=args.smoothing,
                samples_per_segment=args.samples,
            ),
        )
        out_path = write_feature_script(translated, args.output)
        npaths = sum(len(v) for v in translated.values())
        print(f"[landmarks] Wrote {len(translated)} features ({npaths} strokes) to {out_path}")

    if args.run:
        code = run_generated_script(out_path)
        if code != 0:
            return code

    return 0


if __name__ == "__main__":
    sys.exit(main())
