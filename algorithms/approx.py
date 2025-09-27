import time
import random

def vertex_cover_approx(graph, size_, res, seed=None):
    """
    2-Approximation algorithm for Minimum Vertex Cover.
    - Picks both endpoints of each uncovered edge.
    - Guarantees solution ≤ 2 × OPT.

    Parameters:
        graph (nx.Graph): Input graph
        size_ (list): Output container for cover size (list so caller can mutate)
        res (list): Output container for cover nodes
        seed (int, optional): Random seed to shuffle edges

    Returns:
        dict: {"cover": list, "size": int, "runtime": float}
    """

    start = time.time()

    # Collect edges and shuffle to avoid bias
    edges = list(graph.edges())
    if seed is not None:
        random.seed(seed)
    random.shuffle(edges)

    cover = set()
    for u, v in edges:
        if u not in cover and v not in cover:
            cover.add(u)
            cover.add(v)

    runtime = time.time() - start

    # Save results into provided containers (backward compatibility)
    size_.append(len(cover))
    res.append(list(cover))

    return {
        "cover": list(cover),
        "size": len(cover),
        "runtime": runtime
    }
