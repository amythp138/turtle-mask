"""Turn MediaPipe undirected edge sets into ordered vertex sequences for polylines."""

from __future__ import annotations

from collections import defaultdict


def _components_vertices(edges: list[tuple[int, int]]) -> list[set[int]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for a, b in edges:
        adj[a].add(b)
        adj[b].add(a)
    seen: set[int] = set()
    comps: list[set[int]] = []
    for start in adj:
        if start in seen:
            continue
        stack = [start]
        comp: set[int] = set()
        while stack:
            v = stack.pop()
            if v in comp:
                continue
            comp.add(v)
            seen.add(v)
            for w in adj[v]:
                if w not in comp:
                    stack.append(w)
        comps.append(comp)
    return comps


def _adj_multigraph(edges: list[tuple[int, int]]) -> dict[int, list[int]]:
    """Adjacency as multisets (duplicate edges preserved)."""
    adj: dict[int, list[int]] = defaultdict(list)
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    return dict(adj)


def _pop_edge(adj: dict[int, list[int]], u: int, v: int) -> None:
    adj[u].remove(v)
    adj[v].remove(u)


def _eulerian_vertex_path(adj: dict[int, list[int]]) -> list[int] | None:
    """
    Return an Eulerian trail (vertex list) or None if one does not exist.
    Expects a *copy* of the adjacency that this function may empty.
    """
    total = sum(len(ns) for ns in adj.values()) // 2
    if total == 0:
        return None

    deg = {v: len(ns) for v, ns in adj.items()}
    odds = [v for v, d in deg.items() if d % 2 == 1]
    if len(odds) not in (0, 2):
        return None

    # Start: odd vertex if any, else any with edges
    if odds:
        start = odds[0]
    else:
        start = next(v for v, ns in adj.items() if ns)

    stack: list[int] = [start]
    trail: list[int] = []

    while stack:
        v = stack[-1]
        if adj.get(v):
            u = adj[v][-1]
            _pop_edge(adj, v, u)
            stack.append(u)
        else:
            trail.append(stack.pop())

    trail.reverse()
    if len(trail) < 2:
        return None
    if any(adj.values()):
        return None
    return trail


def _greedy_chain_path(edges: list[tuple[int, int]]) -> list[int]:
    """Longest simple path by extending from a seed edge (no Eulerian guarantee)."""
    if not edges:
        return []
    adj = _adj_multigraph(edges)
    best: list[int] = []

    def grow_from(a: int, b: int) -> list[int]:
        path = [a, b]
        used: set[tuple[int, int]] = {tuple(sorted((a, b)))}
        prev, curr = a, b
        for _ in range(len(edges) * 2 + 5):
            cands = [w for w in adj[curr] if w != prev and tuple(sorted((curr, w))) not in used]
            if not cands:
                break
            nxt = cands[0]
            used.add(tuple(sorted((curr, nxt))))
            path.append(nxt)
            prev, curr = curr, nxt
        return path

    for a, b in edges:
        for cand in (grow_from(a, b), grow_from(b, a)):
            if len(cand) > len(best):
                best = cand
    return best


def edges_to_vertex_paths(edges: frozenset[tuple[int, int]]) -> list[tuple[list[int], bool]]:
    """
    Split edge sets into ordered vertex paths (one per connected component).

    Each entry is ``(vertex_indices, is_closed_loop)`` for spline fitting.
    Prefer Eulerian trails so each mesh edge is drawn once when possible.
    """
    edge_list = [(int(a), int(b)) for a, b in edges]
    if not edge_list:
        return []

    paths: list[tuple[list[int], bool]] = []
    for comp in _components_vertices(edge_list):
        sub_edges = [(a, b) for a, b in edge_list if a in comp and b in comp]
        adj_copy = _adj_multigraph(sub_edges)
        trail = _eulerian_vertex_path(adj_copy)
        if trail is not None:
            closed = len(trail) > 2 and trail[0] == trail[-1]
            if closed:
                trail = trail[:-1]
            paths.append((trail, closed))
        else:
            gpath = _greedy_chain_path(sub_edges)
            paths.append((gpath, False))

    return paths
