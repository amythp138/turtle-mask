# Copyright 2021 The MediaPipe Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Vendored subset: canonical Face Mesh connection strips for outline drawing.

FACEMESH_LIPS = frozenset(
    [
        (61, 146),
        (146, 91),
        (91, 181),
        (181, 84),
        (84, 17),
        (17, 314),
        (314, 405),
        (405, 321),
        (321, 375),
        (375, 291),
        (61, 185),
        (185, 40),
        (40, 39),
        (39, 37),
        (37, 0),
        (0, 267),
        (267, 269),
        (269, 270),
        (270, 409),
        (409, 291),
        (78, 95),
        (95, 88),
        (88, 178),
        (178, 87),
        (87, 14),
        (14, 317),
        (317, 402),
        (402, 318),
        (318, 324),
        (324, 308),
        (78, 191),
        (191, 80),
        (80, 81),
        (81, 82),
        (82, 13),
        (13, 312),
        (312, 311),
        (311, 310),
        (310, 415),
        (415, 308),
    ]
)

FACEMESH_LEFT_EYE = frozenset(
    [
        (263, 249),
        (249, 390),
        (390, 373),
        (373, 374),
        (374, 380),
        (380, 381),
        (381, 382),
        (382, 362),
        (263, 466),
        (466, 388),
        (388, 387),
        (387, 386),
        (386, 385),
        (385, 384),
        (384, 398),
        (398, 362),
    ]
)

FACEMESH_LEFT_EYEBROW = frozenset(
    [
        (276, 283),
        (283, 282),
        (282, 295),
        (295, 285),
        (300, 293),
        (293, 334),
        (334, 296),
        (296, 336),
    ]
)

FACEMESH_RIGHT_EYE = frozenset(
    [
        (33, 7),
        (7, 163),
        (163, 144),
        (144, 145),
        (145, 153),
        (153, 154),
        (154, 155),
        (155, 133),
        (33, 246),
        (246, 161),
        (161, 160),
        (160, 159),
        (159, 158),
        (158, 157),
        (157, 173),
        (173, 133),
    ]
)

FACEMESH_RIGHT_EYEBROW = frozenset(
    [
        (46, 53),
        (53, 52),
        (52, 65),
        (65, 55),
        (70, 63),
        (63, 105),
        (105, 66),
        (66, 107),
    ]
)

FACEMESH_FACE_OVAL = frozenset(
    [
        (10, 338),
        (338, 297),
        (297, 332),
        (332, 284),
        (284, 251),
        (251, 389),
        (389, 356),
        (356, 454),
        (454, 323),
        (323, 361),
        (361, 288),
        (288, 397),
        (397, 365),
        (365, 379),
        (379, 378),
        (378, 400),
        (400, 377),
        (377, 152),
        (152, 148),
        (148, 176),
        (176, 149),
        (149, 150),
        (150, 136),
        (136, 172),
        (172, 58),
        (58, 132),
        (132, 93),
        (93, 234),
        (234, 127),
        (127, 162),
        (162, 21),
        (21, 54),
        (54, 103),
        (103, 67),
        (67, 109),
        (109, 10),
    ]
)

def _partition_facemesh_edges(edges: frozenset[tuple[int, int]]) -> list[frozenset[tuple[int, int]]]:
    """Split a disjoint union of mesh strips into connected edge sets."""
    edge_list = [(int(a), int(b)) for a, b in edges]
    from collections import defaultdict

    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in edge_list:
        adj[a].add(b)
        adj[b].add(a)
    seen: set[int] = set()
    comps: list[frozenset[tuple[int, int]]] = []
    for start in adj:
        if start in seen:
            continue
        stack = [start]
        verts: set[int] = set()
        while stack:
            v = stack.pop()
            if v in verts:
                continue
            verts.add(v)
            seen.add(v)
            for w in adj[v]:
                if w not in verts:
                    stack.append(w)
        sub = frozenset((a, b) for a, b in edge_list if a in verts and b in verts)
        comps.append(sub)
    comps.sort(key=len, reverse=True)
    return comps


_LIPS_PARTITION = _partition_facemesh_edges(FACEMESH_LIPS)
FACEMESH_LIPS_OUTER = _LIPS_PARTITION[0]
FACEMESH_LIPS_INNER = _LIPS_PARTITION[1] if len(_LIPS_PARTITION) > 1 else frozenset()


# Strict nose polylines (Face Mesh indices): bridge + base + nostril arcs — no Eulerian mesh soup.
NOSE_ORDERED_PATHS: tuple[tuple[str, tuple[int, ...], bool], ...] = (
    ("path_nose_bridge", (1, 2, 3, 4, 5, 6), False),
    ("path_nose_base", (279, 278, 440), False),
    ("path_nose_left_nostril", (98, 97, 2), False),
    ("path_nose_right_nostril", (326, 327, 294), False),
)

FEATURE_GROUPS: dict[str, frozenset[tuple[int, int]]] = {
    "path_jawline": FACEMESH_FACE_OVAL,
    "path_left_eye": FACEMESH_LEFT_EYE,
    "path_right_eye": FACEMESH_RIGHT_EYE,
    "path_left_eyebrow": FACEMESH_LEFT_EYEBROW,
    "path_right_eyebrow": FACEMESH_RIGHT_EYEBROW,
    "path_lips_outer": FACEMESH_LIPS_OUTER,
    "path_lips_inner": FACEMESH_LIPS_INNER,
}
