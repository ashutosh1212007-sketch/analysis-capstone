# Courier Delivery & Package Planning System (Capstone Project)

A Python implementation of an end-to-end **Courier Delivery & Package Planning System** integrating algorithm design paradigms across five structured phases: **Divide & Conquer Sorting**, **Dynamic Programming (0/1 Knapsack)**, **Shortest-Path Graph Processing (Dijkstra's Algorithm)**, **Combinatorial Route Approximation (Nearest-Neighbor TSP)**, and **Empirical Scalability Analysis**.

---

## Repository Structure

```text
courier-capstone/
├── README.md                    # Complete project documentation, design & analysis
├── courier_capstone.py          # Core algorithms, tests, and CLI demonstration
├── generate_runtime_chart.py    # Matplotlib script to generate Phase 4 runtime plots
└── assets/
    ├── runtime_chart.png        # Generated runtime scalability chart
    └── terminal_trace.png       # Screenshot of execution output (add after running)
```

---

## Phase 1: Courier Problem Design and Planning

### Problem Statement
A regional courier depot must dispatch a single delivery vehicle with a strict weight capacity $W$ (in kg). Given $n$ pending customer parcels—each with a destination node, weight, priority value, and delivery deadline—the system must:
1. **Prioritize** urgent parcels so tighter deadlines and higher-priority shipments are evaluated first.
2. **Pack** the optimal subset of parcels that maximizes total priority without exceeding vehicle capacity $W$.
3. **Navigate** the road network by computing shortest paths between the depot and selected customer stops.
4. **Sequence** all delivery stops into a closed route starting and ending at the depot with minimal total travel distance.

### Data Model Design
* **`Parcel` (Immutable Record):**
  * `parcel_id` (`str`): Unique shipment tracking ID (e.g., `"P101"`).
  * `customer_id` (`str`): Target vertex in the delivery graph (e.g., `"C1"`).
  * `weight` (`int`): Positive integer weight in kilograms.
  * `priority` (`int`): Non-negative business urgency/value score.
  * `deadline_hr` (`int`): Hours remaining until delivery deadline.
* **`DeliveryGraph` (Weighted Adjacency List):**
  * Vertices $V$: `"DEPOT"` and customer nodes (`"C1"`, `"C2"`, ...).
  * Edges $E$: Non-negative weighted road segments representing distance in kilometers (`km`).

### Algorithmic Pipeline & Selection Rationale

| Pipeline Stage | Algorithm Chosen | Time Complexity | Space Complexity | Why This Technique? |
| :--- | :--- | :--- | :--- | :--- |
| **1. Parcel Prioritization** | **Merge Sort** | $O(n \log n)$ | $O(n)$ | Guarantees $O(n \log n)$ worst-case performance and stability for deterministic multi-key tie-breaking. |
| **2. Vehicle Box Filling** | **0/1 Knapsack (Bottom-Up DP)** | $O(n \cdot W)$ | $O(n \cdot W)$ | Greedy selection by value-to-weight ratio can miss optimal combinations; DP guarantees maximum priority under discrete weight limits and allows exact item backtracking. |
| **3. Road Network Paths** | **Dijkstra's Algorithm (Min-Heap)** | $O((|V| + |E|) \log |V|)$ | $O(|V|)$ | Efficiently finds exact single-source shortest paths over non-negative road networks, handling indirect shortcuts between stops. |
| **4. Delivery Tour Order** | **Nearest-Neighbor TSP** | $O(k^2)$ (for $k$ stops) | $O(k)$ | Exact TSP is NP-hard ($O(k!)$ or $O(k^2 2^k)$); Nearest-Neighbor constructs a practical closed tour in polynomial time. |

---

## Phase 2: Package Prioritization and Box Filling

1. **Multi-Key Sorting:** `merge_sort_parcels()` orders parcels by:
   * Primary key: `deadline_hr` ascending (earliest deadline first)
   * Secondary key: `priority` descending (highest value first)
   * Tertiary key: `parcel_id` ascending (deterministic tie-breaker)
2. **0/1 Knapsack Optimization:** `knapsack_select_parcels()` builds a $(n + 1) \times (W + 1)$ DP matrix where `dp[i][cap]` represents the maximum achievable priority using the first `i` sorted parcels within capacity `cap`:
   $$\text{dp}[i][\text{cap}] = \max\Big(\text{dp}[i-1][\text{cap}],\; \text{dp}[i-1][\text{cap} - w_i] + v_i\Big) \quad \text{if } w_i \le \text{cap}$$
3. **Backtracking:** Traces backward from `dp[n][W]` to recover the exact list of loaded parcels and deferred parcels.

---

## Phase 3: Route Maker and Graph Processing

1. **Stop Deduplication:** If multiple selected parcels belong to the same customer (e.g., `P102` and `P106` both going to `C2`), `nearest_neighbor_tsp()` consolidates stops so each customer is visited once.
2. **All-Pairs Shortest Path Closure:** Runs `DeliveryGraph.dijkstra()` from `"DEPOT"` and each unique delivery stop to obtain true road distances and predecessor trees.
3. **Tour Construction:** Starts at `"DEPOT"`, iteratively moves to the unvisited stop with the smallest Dijkstra shortest-path distance, reconstructs turn-by-turn road segments, and returns to `"DEPOT"`.

---

## Phase 4: Performance Testing and Optimization

### Running the Benchmark & Generating Charts
1. **Run the main demonstration and unit tests:**
   ```bash
   python courier_capstone.py
   ```
2. **Generate the Phase 4 runtime scalability chart (requires `matplotlib`):**
   ```bash
   pip install matplotlib
   python generate_runtime_chart.py
   ```
   This saves `assets/runtime_chart.png` comparing **Merge Sort**, **0/1 Knapsack DP**, and **Dijkstra + TSP Routing** across input sizes $N \in \{10, 50, 150, 400, 800\}$.

![Runtime Scalability Chart](assets/runtime_chart.png)

### Scalability Observations & Future Optimizations
* **Observed Growth:** Merge Sort scales nearly linearly ($O(n \log n)$) and remains sub-millisecond even at $N = 800$. In contrast, 0/1 Knapsack DP ($O(n \cdot W)$) and repeated Dijkstra calls ($O(k \cdot (|V| + |E|) \log |V|)$) dominate total runtime as both parcel count and capacity grow.
* **Space Optimization for Knapsack:** Replacing the 2D DP table with a 1D rolling array iterated in reverse capacity order reduces memory from $O(n \cdot W)$ to $O(W)$ when full table visualization is unnecessary.
* **Route Quality Improvement (2-Opt):** Nearest-Neighbor TSP can occasionally create crossing paths or a long final return leg. Adding a **2-opt local search** post-processing pass improves tour distance with minimal overhead for typical courier stop counts ($k \le 50$).
* **Graph Caching:** Persisting shortest-path distance matrices across daily dispatches on static road maps eliminates redundant Dijkstra runs.

---

## Phase 5: How to Reproduce & Verify Results

1. **Prerequisites:** Python 3.8 or higher (`matplotlib` is optional and only required for `generate_runtime_chart.py`).
2. **Correctness Verification:** `run_correctness_tests()` automatically validates:
   * Multi-key Merge Sort tie-breaking order.
   * 0/1 Knapsack optimality over greedy weight-to-value traps and zero-capacity edge cases.
   * Dijkstra multi-hop shortest path discovery (`DEPOT -> A -> B` beating a heavier direct edge).
   * Duplicate-customer stop consolidation in TSP routing.
3. **Submission Evidence Checklist:**
   * [x] Complete source code (`courier_capstone.py`)
   * [x] Benchmark visualization script (`generate_runtime_chart.py`) and chart (`assets/runtime_chart.png`)
   * [ ] Add a screenshot of your terminal execution output as `assets/terminal_trace.png`
<img width="1861" height="1078" alt="Screenshot 2026-12-04 233006" src="https://github.com/user-attachments/assets/912ae83f-ca81-4e0a-85a8-f4de14379228" />
