"""
Phase 4 Benchmark Visualization Script
Runs the courier planning pipeline across multiple dataset sizes and generates
a publication-ready runtime comparison chart saved to `assets/runtime_chart.png`.

Usage:
    pip install matplotlib
    python generate_runtime_chart.py
"""

from pathlib import Path
import matplotlib.pyplot as plt

from courier_capstone import run_performance_benchmarks


def plot_runtime_benchmarks(output_path: str = "assets/runtime_chart.png") -> None:
    dataset_sizes = [10, 50, 100, 200, 400, 600, 800]
    results = run_performance_benchmarks(dataset_sizes)

    n_vals = [int(r["n"]) for r in results]
    sort_ms = [r["sort_ms"] for r in results]
    dp_ms = [r["dp_ms"] for r in results]
    route_ms = [r["route_ms"] for r in results]
    total_ms = [r["total_ms"] for r in results]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

    # Left Subplot: Line plot comparing major algorithmic stages
    ax1.plot(n_vals, total_ms, marker="o", linewidth=2.2, color="#1f2937", label="Total Pipeline")
    ax1.plot(n_vals, dp_ms, marker="s", linewidth=1.8, color="#2563eb", label="0/1 Knapsack DP  O(N·W)")
    ax1.plot(n_vals, route_ms, marker="^", linewidth=1.8, color="#16a34a", label="Dijkstra + NN-TSP")
    ax1.plot(n_vals, sort_ms, marker="d", linewidth=1.8, color="#d97706", label="Merge Sort  O(N log N)")

    ax1.set_title("Runtime Scaling by Algorithmic Phase", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Number of Parcels (N)", fontsize=10)
    ax1.set_ylabel("Execution Time (ms)", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(frameon=True, fontsize=8.5)

    # Right Subplot: Stacked bar breakdown of runtime share per input size
    x_labels = [str(n) for n in n_vals]
    ax2.bar(x_labels, sort_ms, color="#d97706", label="Merge Sort")
    ax2.bar(x_labels, dp_ms, bottom=sort_ms, color="#2563eb", label="0/1 Knapsack DP")
    bottom_route = [s + d for s, d in zip(sort_ms, dp_ms)]
    ax2.bar(x_labels, route_ms, bottom=bottom_route, color="#16a34a", label="Dijkstra + NN-TSP")

    ax2.set_title("Step-by-Step Time Breakdown", fontsize=12, fontweight="bold", pad=10)
    ax2.set_xlabel("Number of Parcels (N)", fontsize=10)
    ax2.set_ylabel("Cumulative Time (ms)", fontsize=10)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax2.legend(frameon=True, fontsize=8.5)

    fig.suptitle(
        "Courier Capstone — Phase 4 Performance & Scalability Analysis",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    print(f"Saved runtime scalability chart to: {output_path}")


if __name__ == "__main__":
    plot_runtime_benchmarks()