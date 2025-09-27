# run_all_tests.py (Updated for full-scale experiments)
import subprocess
import csv
from datetime import datetime

# Algorithms and topologies to test
algorithms = ["greedy", "approximation", "genetic"]
topologies = [
    "barabasi_albert",
    "erdos_renyi",
    "star",
    "balanced_tree",
    "binomial_tree",
    "newman_watts_strogatz"
]

# Large graph sizes per professor's request: 0.9M → 0.1M
graph_sizes = [900_000, 800_000, 700_000, 600_000, 500_000,
               400_000, 300_000, 200_000, 100_000]

# Where to save results
filename = f"PACE_edge_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"

with open(filename, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "Algorithm", "Topology", "Vertices", "Edges",
        "Nodes_with_Image", "Cost_Function", "Execution_Time_s", "Status"
    ])

    for algo in algorithms:
        for topo in topologies:
            for size in graph_sizes:
                print(f"\n⚡ Running: {algo} + {topo} + size={size:,}")
                try:
                    result = subprocess.run(
                        ["python3", "grapher.py", algo, topo, str(size)],
                        capture_output=True, text=True, timeout=3600  # 1 hr cap per run
                    )
                    output = result.stdout + "\n" + result.stderr

                    # Defaults
                    vertices = edges = nodes_with_image = cost = runtime = "-"
                    status = "OK"

                    # Parse grapher.py output
                    for line in output.splitlines():
                        if "--Vertices:" in line and "--Edges:" in line:
                            parts = line.replace("✅", "").replace(",", "").split()
                            try:
                                vertices = parts[2]
                                edges = parts[4]
                            except Exception:
                                pass
                        elif "Total nodes with images:" in line:
                            nodes_with_image = line.split(":")[-1].strip()
                        elif "Cost function:" in line:
                            cost = line.split(":")[-1].strip()
                        elif "Execution Time:" in line:
                            runtime = line.split(":")[-1].strip()
                        elif "timeout" in line.lower():
                            status = "Timeout"
                            runtime = f"timeout (120s)"

                    if result.returncode != 0 and status != "Timeout":
                        status = f"ErrorCode {result.returncode}"

                    writer.writerow([
                        algo, topo, vertices, edges,
                        nodes_with_image, cost, runtime, status
                    ])
                    f.flush()  # ✅ ensures CSV is saved after every run

                except subprocess.TimeoutExpired:
                    print(f"⏳ Hard Timeout for {algo} + {topo} + {size:,}")
                    writer.writerow([algo, topo, size, "-", "-", "-", "-", "Hard Timeout (3600s)"])
                    f.flush()

                except Exception as e:
                    print(f"❌ Error with {algo} + {topo} + {size:,}: {e}")
                    writer.writerow([algo, topo, size, "-", "-", "-", "-", "Error"])
                    f.flush()

print(f"\n✅ Full test complete. Results saved to {filename}")
