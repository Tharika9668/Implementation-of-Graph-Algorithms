#	This file is part of Distributed Image Placer.
#
#    Distributed Image Placer is free software: you can redistribute it and/or modify
#    it under the terms of the GNU General Public License as published by
#    the Free Software Foundation, either version 3 of the License, or
#    (at your option) any later version.
#
#    Distributed Image Placer is distributed in the hope that it will be useful,
#    but WITHOUT ANY WARRANTY; without even the implied warranty of
#    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#    GNU General Public License for more details.
#
#    You should have received a copy of the GNU General Public License
#    along with Distributed Image Placer.  If not, see https://www.gnu.org/licenses/.

import time
from pulp import LpMinimize, LpProblem, LpStatus, LpVariable, lpSum

class ilp_model:
    
    def __init__(self, graph, volume):
        self.graph = graph
        self.volume = volume

    # Debug version (kept as-is but with runtime)
    def solve1(self):
        start = time.time()
        self.model = LpProblem(name="minVertexCover_debug", sense=LpMinimize)

        activation = LpVariable.dicts("activation",
                                      (n for n in range(self.graph.number_of_nodes())),
                                      cat='Binary')

        self.model += lpSum([
            activation[n] * (self.volume / self.graph[n][d]['capacity'])
            for n in range(self.graph.number_of_nodes())
            for d in range(self.graph.number_of_nodes())
            if d != n and n in self.graph and d in self.graph[n]
        ]) >= 0.001

        self.model += lpSum([
            activation[n] * (self.volume / self.graph[n][d]['capacity'])
            for n in range(self.graph.number_of_nodes())
            for d in range(self.graph.number_of_nodes())
            if d != n and n in self.graph and d in self.graph[n]
        ])

        status = self.model.solve()
        runtime = time.time() - start

        print(f"status: {self.model.status}, {LpStatus[self.model.status]}")
        print(f"objective: {self.model.objective.value()}")
        for var in self.model.variables():
            print(f"{var.name}: {var.value()}")
        print()

        return {
            'statusCode': self.model.status,
            'status': LpStatus[self.model.status],
            'objective': self.model.objective.value(),
            'variables': self.model.variables(),
            'runtime': runtime
        }

    # Main solver
    def solve(self):
        start = time.time()
        self.model = LpProblem(name="minVertexCover", sense=LpMinimize)

        # Decision variables
        activation = LpVariable.dicts("activation", (n for n in self.graph.nodes), cat='Integer', lowBound=0)
        transfered = LpVariable.dicts("transfered", (edge for edge in self.graph.edges), cat='Integer', lowBound=0)

        # Each node must get >= volume through incident edges
        for n in self.graph:
            self.model += lpSum([
                transfered[edge] for edge in self.graph.edges if edge[0] == n or edge[1] == n
            ]) >= self.volume

        # Flow conservation per edge
        for edge in self.graph.edges:
            self.model += transfered[edge] <= self.volume * (
                activation[edge[0]] + activation[edge[1]]
            ) * self.graph.number_of_nodes()

        # Objective = total placement + edge usage/capacity
        self.model += lpSum(
            [activation[n] * self.volume for n in self.graph] +
            [transfered[edge] * (1 / self.graph.edges[edge[0], edge[1]]['capacity']) for edge in self.graph.edges]
        )

        status = self.model.solve()
        runtime = time.time() - start

        # Extract solution
        cover_nodes = [int(var.name.split('_')[1]) for var in self.model.variables()
                       if "activation" in var.name and var.value() > 0.5]
        cost = self.model.objective.value()

        print(f"✅ ILP completed | status={LpStatus[self.model.status]} | "
              f"cover size={len(cover_nodes)} | cost={cost:.2f} | runtime={runtime:.2f}s")

        return {
            'statusCode': self.model.status,
            'status': LpStatus[self.model.status],
            'cover': cover_nodes,
            'cost': cost,
            'runtime': runtime,
            'variables': self.model.variables()
        }
