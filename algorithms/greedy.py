import time
import heapq
import networkx as nx

# ---------------------------------------------------
# Greedy Algorithm for Minimum Vertex Cover
# ---------------------------------------------------
def minimum_vertex_cover_greedy(graph, res, imageSize=None, log_interval=1_000_000):
    """
    Greedy Vertex Cover:
    Picks highest-degree nodes iteratively until all edges are covered.
    Uses a max-heap based on node degree.
    Returns dict: {cover, cover_size, runtime, cost}
    """
    start_time = time.time()
    edges = set(graph.edges())
    degrees = dict(graph.degree())

    # Build max-heap by degree (negative degree for max-heap)
    heap = [(-deg, node) for node, deg in degrees.items()]
    heapq.heapify(heap)

    visited = set()
    mvc = set()
    count = 0

    while edges:
        count += 1

        if count % log_interval == 0:
            print(f"[INFO][Greedy] Step {count:,} | Remaining edges: {len(edges):,} | Cover size: {len(mvc):,}")

        # Pick the highest-degree unvisited node
        while heap:
            neg_deg, u = heapq.heappop(heap)
            if u not in visited:
                break
        else:
            break  # heap exhausted

        visited.add(u)
        mvc.add(u)

        # Remove all incident edges
        for v in graph.neighbors(u):
            edges.discard((u, v))
            edges.discard((v, u))

    runtime = time.time() - start_time
    cover_size = len(mvc)

    # Cost function: |cover| + (edge usage / capacity)
    cost = cover_size
    if imageSize is not None:
        cost += sum(graph.edges[edge]['usage'] / graph.edges[edge]['capacity'] for edge in graph.edges)

    # Store structured results
    result = {
        "cover": list(mvc),
        "cover_size": cover_size,
        "runtime": runtime,
        "cost": cost
    }
    res.append(result)

    print(f"[DONE][Greedy] Cover size: {cover_size:,}")
    print(f"[TIME][Greedy] {runtime:.2f} seconds | Cost={cost:.2f}")
    return result


# ---------------------------------------------------
# Hybrid Greedy Algorithm for Minimum Vertex Cover
# ---------------------------------------------------
def get_degrees(graph):
    """Return dictionary of node -> degree."""
    return {node: deg for node, deg in graph.degree()}

def get_heap(nodes, degrees, visited):
    """Rebuild a max-heap of nodes by degree, skipping visited ones."""
    heap_data = [(-degrees[node], node) for node in nodes if not visited[node] and degrees[node] > 0]
    heapq.heapify(heap_data)
    return heap_data

def remove_edges_and_update_degrees(edges_to_remove, edges, degrees, visited):
    """Remove edges and update degrees safely."""
    for u, v in edges_to_remove:
        edges.discard((u, v))
        edges.discard((v, u))
        if degrees[v] > 0:
            degrees[v] -= 1
            if degrees[v] <= 0:
                visited[v] = True

def minimum_vertex_cover_hybrid_greedy(graph, res, imageSize=None, log_interval=1_000_000):
    """
    Hybrid Greedy Vertex Cover:
    - Pre-processes degree-1 nodes.
    - Then runs greedy with periodic heap rebuilds for efficiency.
    Returns dict: {cover, cover_size, runtime, cost}
    """
    start_time = time.time()
    mvc = set()
    visited = {node: False for node in graph.nodes()}
    degrees = get_degrees(graph)
    edges = set(graph.edges())
    nodes = list(graph.nodes())

    # Pre-process degree-1 nodes (forced neighbors into cover)
    for node in nodes:
        if degrees[node] == 1 and not visited[node]:
            visited[node] = True
            for u, v in graph.edges([node]):
                if degrees[v] > 1:
                    edges.discard((u, v))
                    edges.discard((v, u))
                    if degrees[v] > 0:
                        degrees[v] -= 1
                        if degrees[v] <= 0:
                            visited[v] = True

    heap = get_heap(nodes, degrees, visited)
    count = 0
    heap_update_factor = max(len(nodes) // 2, 100_000)

    while edges:
        count += 1

        if count % log_interval == 0:
            print(f"[INFO][Hybrid] Step {count:,} | Remaining edges: {len(edges):,} | Cover size: {len(mvc):,}")

        # Periodic heap rebuild to avoid stale degrees
        if count >= heap_update_factor:
            count = 0
            heap = get_heap(nodes, degrees, visited)

        # Pick highest-degree unvisited node
        while heap:
            _, node_index = heapq.heappop(heap)
            if not visited[node_index]:
                break
        else:
            break

        visited[node_index] = True
        mvc.add(node_index)
        remove_edges_and_update_degrees(graph.edges([node_index]), edges, degrees, visited)

    runtime = time.time() - start_time
    cover_size = len(mvc)

    # Cost function
    cost = cover_size
    if imageSize is not None:
        cost += sum(graph.edges[edge]['usage'] / graph.edges[edge]['capacity'] for edge in graph.edges)

    # Store structured results
    result = {
        "cover": list(mvc),
        "cover_size": cover_size,
        "runtime": runtime,
        "cost": cost
    }
    res.append(result)

    print(f"[DONE][Hybrid] Cover size: {cover_size:,}")
    print(f"[TIME][Hybrid] {runtime:.2f} seconds | Cost={cost:.2f}")
    return result
