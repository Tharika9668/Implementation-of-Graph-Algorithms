import time
import numpy as np
from random import randint, uniform, choice, shuffle

# global configuration settings
population_size = 20
elite_population_size = 4
mutation_probability = 0.04
num_iterations = 5

# Weighted choice helper
def weighted_choice(choices, weights):
    normalized_weights = np.array(weights) / np.sum(weights)
    threshold = uniform(0, 1)
    total = 1
    for index, normalized_weight in enumerate(normalized_weights):
        total -= normalized_weight
        if total < threshold:
            return choices[index]

# ---------------- VertexCover Class ----------------
class VertexCover:
    def __init__(self, associated_population=None):
        self.associated_population = associated_population
        self.chromosomes = [randint(0, 1) for _ in range(len(self.associated_population.graph.nodes()))]

        self.vertexarray = np.array([False for _ in range(len(self.associated_population.graph.nodes()))])
        self.chromosomenumber = 0
        self.vertexlist = np.array([])
        self.transfered = {edge: 0 for edge in self.associated_population.graph.edges}

        self.index = -1
        self.fitness = 0.0
        self.diversity = 0.0
        self.fitness_rank = -1
        self.diversity_rank = -1
        self.evaluated_fitness = False

    def evaluate_fitness(self):
        if not self.evaluated_fitness:
            original_graph = self.associated_population.graph.copy()
            imageSize = self.associated_population.imageSize

            self.vertexarray = np.array([False for _ in range(len(original_graph.nodes()))])
            self.transfered = {edge: 0 for edge in self.associated_population.graph.edges}
            self.chromosomenumber = 0

            while len(original_graph.edges) > 0:
                node_list = list(original_graph.nodes)
                shuffle(node_list)

                # remove degree-1 vertices
                degree_one_vertex_found = False
                for vertex in node_list:
                    if (original_graph.degree[vertex] == 1 and 
                        original_graph.degree[list(original_graph.neighbors(vertex))[0]] == 1):
                        degree_one_vertex_found = True
                        neighbors = list(original_graph.neighbors(vertex))
                        adjvertex = neighbors[0]
                        self.vertexarray[adjvertex] = True

                        removed_subgraph = neighbors + [vertex]
                        original_graph.remove_nodes_from(removed_subgraph)

                        if (vertex, adjvertex) in self.transfered:
                            self.transfered[(vertex, adjvertex)] += imageSize
                        else:
                            self.transfered[(adjvertex, vertex)] += imageSize
                        break

                if not degree_one_vertex_found:
                    vertex = choice(list(original_graph.nodes))
                    if original_graph.degree[vertex] >= 2:
                        if self.chromosomes[self.chromosomenumber] == 0:
                            for othervertex in original_graph.neighbors(vertex):
                                self.vertexarray[othervertex] = True
                                if (vertex, othervertex) in self.transfered:
                                    self.transfered[(vertex, othervertex)] += imageSize
                                else:
                                    self.transfered[(othervertex, vertex)] += imageSize
                            removed_subgraph = list(original_graph.neighbors(vertex)) + [vertex]
                            original_graph.remove_nodes_from(removed_subgraph)
                        else:
                            self.vertexarray[vertex] = True
                            original_graph.remove_node(vertex)

                        self.chromosomenumber += 1
                        continue

            self.vertexlist = np.where(self.vertexarray == True)[0]
            self.fitness = 1000 / (len(self.vertexlist) + sum([
                self.transfered[edge] / self.associated_population.graph.edges[edge[0], edge[1]]['capacity'] 
                for edge in self.associated_population.graph.edges
            ]))
            self.evaluated_fitness = True

        return self.fitness

    def mutate(self):
        if self.chromosomenumber > 0:
            index = randint(0, self.chromosomenumber)
        else:
            index = 0
        self.chromosomes[index] = 1 - self.chromosomes[index]
        self.evaluated_fitness = False
        self.evaluate_fitness()

    def __len__(self):
        return len(self.vertexlist)

    def __iter__(self):
        return iter(self.vertexlist)

# ---------------- Population Class ----------------
class Population:
    def __init__(self, G, size, volume):
        self.vertexcovers = []
        self.size = size
        self.graph = G.copy()
        self.imageSize = volume

        for i in range(self.size):
            vc = VertexCover(self)
            vc.evaluate_fitness()
            vc.index = i
            self.vertexcovers.append(vc)

        self.evaluated_fitness_ranks = False
        self.evaluated_diversity_ranks = False
        self.mean_fitness = 0
        self.mean_diversity = 0
        self.mean_vertex_cover_size = 0
        self.average_vertices = np.zeros((len(self.graph.nodes()), 1))

    def evaluate_fitness_ranks(self):
        if not self.evaluated_fitness_ranks:
            for vc in self.vertexcovers:
                vc.fitness = vc.evaluate_fitness()
                self.mean_fitness += vc.fitness
                self.mean_vertex_cover_size += len(vc)
            self.mean_fitness /= self.size
            self.mean_vertex_cover_size /= self.size
            self.vertexcovers.sort(key=lambda vc: vc.fitness, reverse=True)
            for rank, vc in enumerate(self.vertexcovers):
                vc.fitness_rank = rank
            self.evaluated_fitness_ranks = True

    def evaluate_diversity_ranks(self):
        if not self.evaluated_diversity_ranks:
            for vc in self.vertexcovers:
                self.average_vertices[vc.vertexlist] += 1
            self.average_vertices /= self.size
            for vc in self.vertexcovers:
                vc.diversity = np.sum(np.abs(vc.vertexlist - self.average_vertices)) / self.size
                self.mean_diversity += vc.diversity
            self.mean_diversity /= self.size
            self.vertexcovers.sort(key=lambda vc: vc.diversity, reverse=True)
            for rank, vc in enumerate(self.vertexcovers):
                vc.diversity_rank = rank
            self.evaluated_diversity_ranks = True

    def breed(self):
        self.vertexcovers.sort(key=lambda vc: vc.fitness_rank)
        newpop = self.vertexcovers[:elite_population_size]
        weights = [1 / (1 + vc.fitness_rank + vc.diversity_rank) for vc in self.vertexcovers]
        while len(newpop) < population_size:
            p1 = weighted_choice(list(range(population_size)), weights)
            p2 = weighted_choice(list(range(population_size)), weights)
            while p1 == p2:
                p1 = weighted_choice(list(range(population_size)), weights)
                p2 = weighted_choice(list(range(population_size)), weights)
            c1, c2 = crossover(self.vertexcovers[p1], self.vertexcovers[p2])
            newpop.extend([c1, c2])
        self.vertexcovers = newpop
        self.evaluated_fitness_ranks = False
        self.evaluated_diversity_ranks = False

    def mutate(self):
        for vc in self.vertexcovers:
            if uniform(0, 1) < mutation_probability:
                vc.mutate()
                vc.evaluate_fitness()
                self.evaluated_fitness_ranks = False
                self.evaluated_diversity_ranks = False

# ---------------- Crossover ----------------
def crossover(parent1, parent2):
    if parent1.associated_population != parent2.associated_population:
        raise ValueError("Parents belong to different populations.")
    c1 = VertexCover(parent1.associated_population)
    c2 = VertexCover(parent2.associated_population)
    split_point = randint(0, min(parent1.chromosomenumber, parent2.chromosomenumber))
    c1.chromosomes = parent1.chromosomes[:split_point] + parent2.chromosomes[split_point:]
    c2.chromosomes = parent2.chromosomes[:split_point] + parent1.chromosomes[split_point:]
    c1.evaluate_fitness()
    c2.evaluate_fitness()
    return c1, c2

# ---------------- Genetic Algorithm Wrapper ----------------
def vertex_cover_genetic(G, res, imageSize):
    start = time.time()
    population = Population(G, population_size, imageSize)
    population.evaluate_fitness_ranks()
    population.evaluate_diversity_ranks()

    for _ in range(num_iterations):
        population.breed()
        population.mutate()
        population.evaluate_fitness_ranks()
        population.evaluate_diversity_ranks()

    best_vc = max(population.vertexcovers, key=lambda vc: vc.fitness)
    cover_list = best_vc.vertexlist.tolist()
    fitness = best_vc.fitness
    runtime = time.time() - start

    # Backward compatibility with old code
    res.append(cover_list)
    res.append(fitness)
    res.append(best_vc.transfered)

    print(f"✅ Genetic completed | Fitness={fitness:.4f} | Cover size={len(cover_list)} | Runtime={runtime:.2f}s")

    return {
        "cover": cover_list,
        "size": len(cover_list),
        "fitness": fitness,
        "runtime": runtime
    }
