"""
================================================================================
CAPSTONE ASSIGNMENT: COURIER DELIVERY & PACKAGE PLANNING SYSTEM
================================================================================
Language: Python 3.8+ (Standard Library Only - Zero External Dependencies)

Covers All Five Prescribed Phases:
  - Phase 1: Problem Architecture, Data Models, & Algorithmic Pipeline Design
  - Phase 2: Package Prioritization (Merge Sort) & Box Filling (0/1 Knapsack DP)
  - Phase 3: Route Maker (Weighted Graph, Dijkstra Shortest Path, Nearest-Neighbor TSP)
  - Phase 4: Multi-Scale Performance Benchmarking, Correctness Tests, & Optimization Notes
  - Phase 5: Structured Execution Trace, Complexity Analysis, & Report Summary
================================================================================
"""

from dataclasses import dataclass
import heapq
import random
import time
from typing import Dict, List, Optional, Tuple


# ==============================================================================
# PHASE 1: COURIER PROBLEM DESIGN AND PLANNING (DATA MODELS)
# ==============================================================================

@dataclass(frozen=True)
class Parcel:
    """
    Represents a single customer parcel waiting at the central depot.

    Attributes:
        parcel_id:   Unique identifier for tracking (e.g., 'P101').
        customer_id: Destination node ID in the road network (e.g., 'C1').
        weight:      Integer weight in kilograms (kg) for knapsack capacity.
        priority:    Business value / urgency score (higher = more important).
        deadline_hr: Delivery deadline in hours from dispatch (lower = more urgent).
    """
    parcel_id: str
    customer_id: str
    weight: int
    priority: int
    deadline_hr: int

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError(f"Parcel {self.parcel_id} weight must be > 0, got {self.weight}.")
        if self.priority < 0:
            raise ValueError(f"Parcel {self.parcel_id} priority must be >= 0, got {self.priority}.")
        if self.deadline_hr <= 0:
            raise ValueError(f"Parcel {self.parcel_id} deadline must be > 0, got {self.deadline_hr}.")


# ==============================================================================
# PHASE 2: PACKAGE PRIORITIZATION (MERGE SORT) & BOX FILLING (0/1 KNAPSACK DP)
# ==============================================================================

def merge_sort_parcels(parcels: List[Parcel]) -> List[Parcel]:
    """
    Sorts parcels deterministically using Merge Sort.

    Sorting Criteria:
      1. Primary:   Earliest deadline first (`deadline_hr` ascending)
      2. Secondary: Highest priority value first (`priority` descending)
      3. Tertiary:  Lexicographical `parcel_id` ascending (tie-breaker)

    Complexity:
      - Time:  O(n log n) guaranteed across best, average, and worst cases
      - Space: O(n) auxiliary space for merging
    """
    if len(parcels) <= 1:
        return parcels[:]

    mid = len(parcels) // 2
    left_half = merge_sort_parcels(parcels[:mid])
    right_half = merge_sort_parcels(parcels[mid:])
    return _merge(left_half, right_half)


def _merge(left: List[Parcel], right: List[Parcel]) -> List[Parcel]:
    """Helper to merge two sorted lists of Parcel objects."""
    merged: List[Parcel] = []
    i = j = 0

    while i < len(left) and j < len(right):
        if _comes_before(left[i], right[j]):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


def _comes_before(a: Parcel, b: Parcel) -> bool:
    """Comparator defining parcel urgency order."""
    if a.deadline_hr != b.deadline_hr:
        return a.deadline_hr < b.deadline_hr
    if a.priority != b.priority:
        return a.priority > b.priority
    return a.parcel_id < b.parcel_id


def knapsack_select_parcels(
    parcels: List[Parcel], capacity: int
) -> Tuple[int, List[Parcel], List[List[int]]]:
    """
    Solves the 0/1 Knapsack problem using bottom-up Dynamic Programming to select
    the optimal subset of parcels maximizing total priority within `capacity`.

    Also incorporates an urgency bonus tie-breaker via input ordering: because
    `parcels` are pre-sorted by deadline/priority, earlier items are preferred
    when multiple subsets yield identical total priority.

    Args:
        parcels:  List of candidate Parcel objects.
        capacity: Maximum integer weight capacity of the delivery vehicle.

    Returns:
        (max_priority, selected_parcels, dp_table)

    Complexity:
        - Time:  O(n * W) where n = len(parcels) and W = capacity
        - Space: O(n * W) to retain the DP table for backtracking & trace output
    """
    if capacity < 0:
        raise ValueError("Vehicle capacity cannot be negative.")

    n = len(parcels)
    dp: List[List[int]] = [[0] * (capacity + 1) for _ in range(n + 1)]

    # Build DP table bottom-up
    for i in range(1, n + 1):
        item = parcels[i - 1]
        w = item.weight
        val = item.priority
        for cap in range(capacity + 1):
            # Option 1: Exclude current parcel
            best_val = dp[i - 1][cap]
            # Option 2: Include current parcel if weight fits
            if w <= cap:
                include_val = dp[i - 1][cap - w] + val
                if include_val > best_val:
                    best_val = include_val
            dp[i][cap] = best_val

    # Backtrack through DP table to identify selected parcels
    selected: List[Parcel] = []
    rem_cap = capacity
    for i in range(n, 0, -1):
        if dp[i][rem_cap] != dp[i - 1][rem_cap]:
            chosen = parcels[i - 1]
            selected.append(chosen)
            rem_cap -= chosen.weight

    selected.reverse()
    return dp[n][capacity], selected, dp


def format_dp_table(dp: List[List[int]], parcels: List[Parcel]) -> str:
    """Formats the 2D Knapsack DP table into a readable ASCII matrix."""
    if not dp or not dp[0]:
        return "(Empty DP Table)"

    max_cap = len(dp[0]) - 1
    header = f"{'Item (wt, val)':<20} | " + " ".join(f"{c:>3}" for c in range(max_cap + 1))
    sep = "-" * len(header)
    lines = [header, sep]

    lines.append(f"{'0: None':<20} | " + " ".join(f"{val:>3}" for val in dp[0]))
    for i, p in enumerate(parcels, start=1):
        label = f"{p.parcel_id} ({p.weight}kg, {p.priority})"
        row_str = " ".join(f"{val:>3}" for val in dp[i])
        lines.append(f"{label:<20} | {row_str}")

    return "\n".join(lines)


# ==============================================================================
# PHASE 3: ROUTE MAKER (GRAPH, DIJKSTRA SHORTEST PATH, & NEAREST-NEIGHBOR TSP)
# ==============================================================================

class DeliveryGraph:
    """
    Weighted adjacency-list graph representing the road network connecting
    the central DEPOT and customer delivery locations.
    """

    def __init__(self) -> None:
        self.adj: Dict[str, List[Tuple[str, float]]] = {}

    def add_node(self, node: str) -> None:
        """Registers a vertex in the graph if not already present."""
        self.adj.setdefault(node, [])

    def add_edge(
        self, u: str, v: str, distance: float, bidirectional: bool = True
    ) -> None:
        """Adds a weighted road segment between nodes `u` and `v`."""
        if distance < 0:
            raise ValueError("Dijkstra's algorithm requires non-negative edge weights.")
        self.add_node(u)
        self.add_node(v)
        self.adj[u].append((v, float(distance)))
        if bidirectional:
            self.adj[v].append((u, float(distance)))

    def dijkstra(self, source: str) -> Tuple[Dict[str, float], Dict[str, str]]:
        """
        Computes single-source shortest paths from `source` to all reachable nodes
        using a binary min-heap priority queue.

        Returns:
            (distances, predecessors)

        Complexity:
            - Time:  O((|V| + |E|) log |V|)
            - Space: O(|V|)
        """
        if source not in self.adj:
            raise KeyError(f"Source node '{source}' does not exist in the graph.")

        distances: Dict[str, float] = {node: float("inf") for node in self.adj}
        predecessors: Dict[str, str] = {}
        distances[source] = 0.0

        min_heap: List[Tuple[float, str]] = [(0.0, source)]

        while min_heap:
            curr_dist, u = heapq.heappop(min_heap)

            # Skip stale heap entries
            if curr_dist > distances[u]:
                continue

            for neighbor, weight in self.adj[u]:
                new_dist = curr_dist + weight
                if new_dist < distances[neighbor]:
                    distances[neighbor] = new_dist
                    predecessors[neighbor] = u
                    heapq.heappush(min_heap, (new_dist, neighbor))

        return distances, predecessors

    @staticmethod
    def reconstruct_path(
        predecessors: Dict[str, str], source: str, target: str
    ) -> List[str]:
        """Reconstructs the exact node sequence from `source` to `target`."""
        if source == target:
            return [source]

        path: List[str] = []
        curr: Optional[str] = target
        while curr is not None:
            path.append(curr)
            if curr == source:
                break
            curr = predecessors.get(curr)

        if not path or path[-1] != source:
            return []  # Target is unreachable from source
        path.reverse()
        return path

    def display_adjacency_list(self) -> str:
        """Returns a formatted string representation of the graph."""
        lines = []
        for node in sorted(self.adj.keys()):
            edges = ", ".join(f"{nbr} ({w:.1f} km)" for nbr, w in sorted(self.adj[node]))
            lines.append(f"  {node:<8} -> {edges if edges else 'No outgoing edges'}")
        return "\n".join(lines)


def nearest_neighbor_tsp(
    graph: DeliveryGraph, depot: str, customer_stops: List[str]
) -> Tuple[List[str], float, List[Tuple[str, str, float, List[str]]]]:
    """
    Approximates the Traveling Salesperson Problem (TSP) tour starting and ending
    at `depot` and visiting every unique node in `customer_stops`.

    Steps:
      1. Deduplicate customer stops (a customer may receive multiple parcels).
      2. Run Dijkstra from `depot` and each unique stop to build an all-pairs
         shortest-path metric closure (handling multi-hop road paths).
      3. Greedily advance to the nearest unvisited stop at each step.
      4. Return from the final stop back to `depot`.

    Returns:
        (stop_sequence, total_distance, leg_details)
        where `leg_details` contains (from_stop, to_stop, leg_km, road_path).
    """
    unique_stops = list(dict.fromkeys(s for s in customer_stops if s != depot))
    relevant_nodes = [depot] + unique_stops

    # Compute shortest paths and predecessor trees from every relevant stop
    dist_matrix: Dict[str, Dict[str, float]] = {}
    pred_matrix: Dict[str, Dict[str, str]] = {}
    for node in relevant_nodes:
        d_map, p_map = graph.dijkstra(node)
        dist_matrix[node] = d_map
        pred_matrix[node] = p_map

    unvisited = set(unique_stops)
    tour: List[str] = [depot]
    leg_details: List[Tuple[str, str, float, List[str]]] = []
    total_distance = 0.0
    current = depot

    # Greedily select nearest unvisited delivery stop
    while unvisited:
        next_stop = min(
            unvisited,
            key=lambda candidate: (dist_matrix[current][candidate], candidate),
        )
        leg_dist = dist_matrix[current][next_stop]
        if leg_dist == float("inf"):
            raise RuntimeError(f"Delivery stop '{next_stop}' is unreachable from '{current}'.")

        road_path = graph.reconstruct_path(pred_matrix[current], current, next_stop)
        leg_details.append((current, next_stop, leg_dist, road_path))
        total_distance += leg_dist
        tour.append(next_stop)
        unvisited.remove(next_stop)
        current = next_stop

    # Final return leg back to the depot
    if len(tour) > 1:
        return_dist = dist_matrix[current][depot]
        if return_dist == float("inf"):
            raise RuntimeError(f"Depot '{depot}' is unreachable from final stop '{current}'.")
        return_path = graph.reconstruct_path(pred_matrix[current], current, depot)
        leg_details.append((current, depot, return_dist, return_path))
        total_distance += return_dist
        tour.append(depot)

    return tour, total_distance, leg_details


# ==============================================================================
# PHASE 4: CORRECTNESS TESTS & MULTI-SIZE PERFORMANCE BENCHMARKING
# ==============================================================================

def run_correctness_tests() -> None:
    """Runs automated assertions verifying edge cases and algorithmic correctness."""
    # 1. Test Merge Sort ordering (deadline ASC, priority DESC, ID ASC)
    p_a = Parcel("P2", "C1", weight=3, priority=50, deadline_hr=4)
    p_b = Parcel("P1", "C2", weight=2, priority=50, deadline_hr=4)
    p_c = Parcel("P3", "C3", weight=4, priority=90, deadline_hr=4)
    p_d = Parcel("P4", "C4", weight=1, priority=10, deadline_hr=2)
    sorted_res = merge_sort_parcels([p_a, p_b, p_c, p_d])
    assert [p.parcel_id for p in sorted_res] == ["P4", "P3", "P1", "P2"], "Merge sort order failed."

    # 2. Test 0/1 Knapsack optimality vs greedy weight-to-value trap
    # Capacity = 10: Item1(6kg, val=30), Item2(5kg, val=20), Item3(5kg, val=20)
    # Optimal is Item2 + Item3 = 40 (not Item1 = 30).
    k_items = [
        Parcel("K1", "C1", weight=6, priority=30, deadline_hr=3),
        Parcel("K2", "C2", weight=5, priority=20, deadline_hr=3),
        Parcel("K3", "C3", weight=5, priority=20, deadline_hr=3),
    ]
    max_val, chosen, _ = knapsack_select_parcels(k_items, capacity=10)
    assert max_val == 40, f"Expected knapsack value 40, got {max_val}"
    assert [p.parcel_id for p in chosen] == ["K2", "K3"], "Knapsack backtracking mismatch."

    # 3. Test Zero Capacity edge case
    zero_val, zero_chosen, _ = knapsack_select_parcels(k_items, capacity=0)
    assert zero_val == 0 and zero_chosen == [], "Zero-capacity knapsack failed."

    # 4. Test Dijkstra multi-hop shortcut (DEPOT -> A -> B = 3 < direct DEPOT -> B = 10)
    g = DeliveryGraph()
    g.add_edge("DEPOT", "A", 1.0)
    g.add_edge("A", "B", 2.0)
    g.add_edge("DEPOT", "B", 10.0)
    dists, preds = g.dijkstra("DEPOT")
    assert dists["B"] == 3.0, f"Expected shortest distance 3.0, got {dists['B']}"
    assert g.reconstruct_path(preds, "DEPOT", "B") == ["DEPOT", "A", "B"]

    # 5. Test TSP with duplicate customer parcels (should visit stop once)
    tour, total_km, _ = nearest_neighbor_tsp(g, "DEPOT", ["B", "B"])
    assert tour == ["DEPOT", "B", "DEPOT"] and total_km == 6.0, "Duplicate stop TSP failed."


def generate_synthetic_dataset(
    num_parcels: int, seed: int = 42
) -> Tuple[List[Parcel], int, DeliveryGraph]:
    """Generates reproducible synthetic parcel lists and road networks of size N."""
    rng = random.Random(seed + num_parcels)
    num_customers = max(6, num_parcels // 3)
    customers = [f"C{i}" for i in range(1, num_customers + 1)]

    parcels = [
        Parcel(
            parcel_id=f"P{i:04d}",
            customer_id=rng.choice(customers),
            weight=rng.randint(1, 12),
            priority=rng.randint(10, 100),
            deadline_hr=rng.randint(1, 12),
        )
        for i in range(1, num_parcels + 1)
    ]

    # Set vehicle capacity to roughly 40% of total parcel weight so DP does non-trivial selection
    total_weight = sum(p.weight for p in parcels)
    capacity = max(15, int(total_weight * 0.40))

    graph = DeliveryGraph()
    nodes = ["DEPOT"] + customers
    # Ensure strong connectivity via a Hamiltonian cycle plus random cross-roads
    for idx, u in enumerate(nodes):
        v_cycle = nodes[(idx + 1) % len(nodes)]
        graph.add_edge(u, v_cycle, float(rng.randint(2, 12)), bidirectional=True)
        for _ in range(2):
            v_rand = rng.choice(nodes)
            if v_rand != u:
                graph.add_edge(u, v_rand, float(rng.randint(3, 25)), bidirectional=True)

    return parcels, capacity, graph


def run_performance_benchmarks(dataset_sizes: List[int]) -> List[Dict[str, float]]:
    """Benchmarks Merge Sort, 0/1 Knapsack DP, and Dijkstra + TSP across dataset sizes."""
    results: List[Dict[str, float]] = []

    for n in dataset_sizes:
        parcels, capacity, graph = generate_synthetic_dataset(n)

        t0 = time.perf_counter()
        sorted_parcels = merge_sort_parcels(parcels)
        t1 = time.perf_counter()

        _, selected_parcels, _ = knapsack_select_parcels(sorted_parcels, capacity)
        t2 = time.perf_counter()

        stops = [p.customer_id for p in selected_parcels]
        tour, total_dist, _ = nearest_neighbor_tsp(graph, "DEPOT", stops)
        t3 = time.perf_counter()

        results.append({
            "n": float(n),
            "capacity": float(capacity),
            "selected_count": float(len(selected_parcels)),
            "unique_stops": float(max(0, len(tour) - 2)),
            "sort_ms": (t1 - t0) * 1000.0,
            "dp_ms": (t2 - t1) * 1000.0,
            "route_ms": (t3 - t2) * 1000.0,
            "total_ms": (t3 - t0) * 1000.0,
            "tour_km": total_dist,
        })

    return results


# ==============================================================================
# PHASE 5: DEMONSTRATION SCENARIO & COMPLETE REPORT OUTPUT
# ==============================================================================

def build_demonstration_scenario() -> Tuple[List[Parcel], int, DeliveryGraph]:
    """Creates a realistic 7-parcel, 6-customer urban courier scenario."""
    parcels = [
        Parcel("P101", "C1", weight=4, priority=70, deadline_hr=4),
        Parcel("P102", "C2", weight=6, priority=95, deadline_hr=2),
        Parcel("P103", "C3", weight=3, priority=50, deadline_hr=5),
        Parcel("P104", "C4", weight=5, priority=85, deadline_hr=2),
        Parcel("P105", "C5", weight=2, priority=45, deadline_hr=6),
        Parcel("P106", "C2", weight=3, priority=65, deadline_hr=3),  # Second parcel for C2
        Parcel("P107", "C6", weight=4, priority=75, deadline_hr=3),
    ]
    vehicle_capacity = 14  # kg

    graph = DeliveryGraph()
    road_segments = [
        ("DEPOT", "C1", 4.0),
        ("DEPOT", "C2", 2.5),
        ("DEPOT", "C6", 6.0),
        ("C1", "C2", 3.0),
        ("C1", "C3", 5.5),
        ("C2", "C4", 4.5),
        ("C2", "C6", 3.5),
        ("C3", "C4", 2.0),
        ("C3", "C5", 4.0),
        ("C4", "C5", 3.0),
        ("C5", "C6", 5.0),
    ]
    for u, v, km in road_segments:
        graph.add_edge(u, v, km, bidirectional=True)

    return parcels, vehicle_capacity, graph


def main() -> None:
    print("=" * 82)
    print("CAPSTONE DEMONSTRATION: COURIER DELIVERY & PACKAGE PLANNING SYSTEM")
    print("=" * 82)

    # --------------------------------------------------------------------------
    # Phase 1 Summary
    # --------------------------------------------------------------------------
    print("\n[PHASE 1] SYSTEM DESIGN & ALGORITHM SELECTION")
    print("-" * 82)
    print("  1. Sorting (Merge Sort)       : O(n log n) -> Prioritizes urgent deadlines.")
    print("  2. Box Packing (0/1 Knapsack) : O(n * W)   -> Maximizes value within weight W.")
    print("  3. Shortest Paths (Dijkstra)  : O((V+E)logV)-> Finds minimum road distances.")
    print("  4. Tour Routing (NN-TSP)      : O(k^2)     -> Orders k delivery stops into tour.")

    # --------------------------------------------------------------------------
    # Phase 2 Execution
    # --------------------------------------------------------------------------
    parcels, capacity, graph = build_demonstration_scenario()
    sorted_parcels = merge_sort_parcels(parcels)

    print("\n[PHASE 2] PACKAGE PRIORITIZATION & 0/1 KNAPSACK BOX FILLING")
    print("-" * 82)
    print("Sorted Parcel Manifest (Deadline ASC, Priority DESC):")
    for idx, p in enumerate(sorted_parcels, start=1):
        print(
            f"  {idx}. {p.parcel_id} | Customer: {p.customer_id} | "
            f"Weight: {p.weight:>2} kg | Priority: {p.priority:>3} | Deadline: {p.deadline_hr}h"
        )

    max_priority, selected_parcels, dp_table = knapsack_select_parcels(sorted_parcels, capacity)
    total_loaded_weight = sum(p.weight for p in selected_parcels)

    print(f"\n0/1 Knapsack DP Table (Vehicle Capacity = {capacity} kg):")
    print(format_dp_table(dp_table, sorted_parcels))

    print(f"\nOptimal Trip Packing Plan (Loaded: {total_loaded_weight}/{capacity} kg | Total Priority: {max_priority}):")
    for p in selected_parcels:
        print(f"  [LOADED] {p.parcel_id} -> {p.customer_id} ({p.weight} kg, Priority {p.priority}, Due {p.deadline_hr}h)")

    excluded_ids = {p.parcel_id for p in sorted_parcels} - {p.parcel_id for p in selected_parcels}
    for p in sorted_parcels:
        if p.parcel_id in excluded_ids:
            print(f"  [DEFERRED] {p.parcel_id} -> {p.customer_id} ({p.weight} kg, Priority {p.priority}, Due {p.deadline_hr}h)")

    # --------------------------------------------------------------------------
    # Phase 3 Execution
    # --------------------------------------------------------------------------
    print("\n[PHASE 3] GRAPH REPRESENTATION, DIJKSTRA SHORTEST PATHS & TSP ROUTE")
    print("-" * 82)
    print("Delivery Network Adjacency List:")
    print(graph.display_adjacency_list())

    depot_dists, depot_preds = graph.dijkstra("DEPOT")
    print("\nShortest Paths from DEPOT (Dijkstra's Algorithm):")
    for node in sorted(graph.adj.keys()):
        if node == "DEPOT":
            continue
        path_str = " -> ".join(graph.reconstruct_path(depot_preds, "DEPOT", node))
        print(f"  DEPOT to {node:<4}: {depot_dists[node]:>5.1f} km | Path: {path_str}")

    delivery_stops = [p.customer_id for p in selected_parcels]
    tour, total_tour_km, leg_details = nearest_neighbor_tsp(graph, "DEPOT", delivery_stops)

    print("\nFinal Nearest-Neighbor TSP Delivery Tour:")
    print(f"  Stop Sequence : {' -> '.join(tour)}")
    print("  Turn-by-Turn Legs:")
    for step, (src, dst, km, road_path) in enumerate(leg_details, start=1):
        print(f"    Leg {step}: {src} -> {dst} ({km:.1f} km) via [{' -> '.join(road_path)}]")
    print(f"  Total Route Distance: {total_tour_km:.2f} km")

    # --------------------------------------------------------------------------
    # Phase 4 Execution
    # --------------------------------------------------------------------------
    print("\n[PHASE 4] CORRECTNESS VERIFICATION & MULTI-SIZE PERFORMANCE BENCHMARK")
    print("-" * 82)
    run_correctness_tests()
    print("  [PASS] All unit & edge-case assertions verified successfully.")

    sizes = [10, 50, 150, 400, 800]
    bench_results = run_performance_benchmarks(sizes)

    print("\nRuntime Scalability Table across Increasing Input Sizes:")
    header = (
        f"  {'Parcels (N)':>11} | {'Cap (W)':>7} | {'Loaded':>6} | {'Stops':>5} | "
        f"{'Sort (ms)':>9} | {'DP (ms)':>9} | {'Graph+TSP (ms)':>14} | {'Total (ms)':>10}"
    )
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in bench_results:
        print(
            f"  {int(row['n']):>11} | {int(row['capacity']):>7} | {int(row['selected_count']):>6} | "
            f"{int(row['unique_stops']):>5} | {row['sort_ms']:>9.3f} | {row['dp_ms']:>9.3f} | "
            f"{row['route_ms']:>14.3f} | {row['total_ms']:>10.3f}"
        )

    # --------------------------------------------------------------------------
    # Phase 5 Summary & Optimization Notes
    # --------------------------------------------------------------------------
    print("\n[PHASE 5] SCALABILITY OBSERVATIONS & FUTURE OPTIMIZATIONS")
    print("-" * 82)
    print("  1. Bottleneck Analysis: As N and capacity W scale together, 0/1 Knapsack DP")
    print("     grows as O(N * W) and all-pairs Dijkstra grows as O(S * (V + E) log V).")
    print("  2. Memory Optimization: Using a 1D rolling DP array reduces knapsack space")
    print("     from O(N * W) to O(W) when full DP table visualization is not required.")
    print("  3. Route Quality Optimization: Nearest-Neighbor TSP is a fast O(S^2) greedy")
    print("     heuristic; applying a 2-opt local search pass can reduce tour length by")
    print("     5-15% on larger stop counts with minimal runtime overhead.")
    print("=" * 82)


if __name__ == "__main__":
    main()