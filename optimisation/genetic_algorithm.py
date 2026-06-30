"""
Smart Emergency Response System
Phase 4 - Genetic Algorithm for Ambulance Dispatch (From Scratch)

Problem:
  Given N patients and M ambulances, find the optimal
  assignment that MINIMIZES total response time (distance).

Chromosome representation:
  A list of length N where chromosome[i] = ambulance index
  assigned to patient i.

  Example (3 patients, 4 ambulances):
  [2, 0, 3] -> Patient 0 -> AMB-03, Patient 1 -> AMB-01, Patient 2 -> AMB-04

GA Steps:
  1. Initialize random population
  2. Evaluate fitness of each chromosome
  3. Select parents (Tournament Selection)
  4. Crossover (Single-Point)
  5. Mutate (Random gene change)
  6. Repeat until max generations
"""

import random
import math
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from search.city_map import AMBULANCES, HOSPITALS


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


class GeneticAlgorithm:
    """
    Optimises ambulance-to-patient assignment using Genetic Algorithm.
    Parameters:
        pop_size       : number of chromosomes in population
        max_generations: how many generations to evolve
        mutation_rate  : probability of mutating a gene (0.0 - 1.0)
        tournament_size: how many chromosomes compete in selection
    """

    def __init__(self, pop_size=50, max_generations=100,
                 mutation_rate=0.1, tournament_size=5):
        self.pop_size        = pop_size
        self.max_generations = max_generations
        self.mutation_rate   = mutation_rate
        self.tournament_size = tournament_size
        self.best_chromosome  = None
        self.best_fitness     = float('inf')
        self.fitness_history  = []
        self.avg_history      = []

    # --- CHROMOSOME & POPULATION ---

    def _random_chromosome(self, n_patients, n_ambulances):
        """Creates one random assignment of ambulances to patients."""
        return [random.randint(0, n_ambulances - 1) for _ in range(n_patients)]

    def _init_population(self, n_patients, n_ambulances):
        """Initialises population with random chromosomes."""
        return [
            self._random_chromosome(n_patients, n_ambulances)
            for _ in range(self.pop_size)
        ]

    # --- FITNESS FUNCTION ---

    def _fitness(self, chromosome, patients, ambulance_list):
        """
        Fitness = total Manhattan distance from each ambulance
        to its assigned patient(s). LOWER = BETTER.
        Penalty added if one ambulance overloaded.
        """
        total_distance = 0
        workload       = [0] * len(ambulance_list)

        for patient_idx, amb_idx in enumerate(chromosome):
            patient_pos = patients[patient_idx]
            amb_pos     = ambulance_list[amb_idx]
            dist        = manhattan(amb_pos, patient_pos)
            total_distance += dist
            workload[amb_idx] += 1

        max_load = max(workload)
        penalty  = max_load * 2 if max_load > 2 else 0
        return total_distance + penalty

    # --- SELECTION: Tournament ---

    def _tournament_select(self, population, fitness_scores):
        """
        Randomly picks tournament_size chromosomes,
        returns the one with lowest (best) fitness.
        """
        competitors = random.sample(range(len(population)), self.tournament_size)
        best_idx    = min(competitors, key=lambda i: fitness_scores[i])
        return population[best_idx][:]

    # --- CROSSOVER: Single Point ---

    def _crossover(self, parent1, parent2):
        """
        Single-point crossover:
          Parent1: [0, 2, 1, 3]
          Parent2: [1, 0, 3, 2]
          Cut at 2:
          Child1:  [0, 2, 3, 2]
          Child2:  [1, 0, 1, 3]
        """
        n         = len(parent1)
        if n <= 1:
            return parent1[:], parent2[:]
        cut_point = random.randint(1, n - 1)
        child1    = parent1[:cut_point] + parent2[cut_point:]
        child2    = parent2[:cut_point] + parent1[cut_point:]
        return child1, child2

    # --- MUTATION: Random Gene ---

    def _mutate(self, chromosome, n_ambulances):
        """
        With probability mutation_rate, changes a random gene
        to prevent premature convergence.
        """
        for i in range(len(chromosome)):
            if random.random() < self.mutation_rate:
                chromosome[i] = random.randint(0, n_ambulances - 1)
        return chromosome

    # --- MAIN RUN LOOP ---

    def run(self, patients, ambulance_list, verbose=True):
        """
        Full GA loop:
          Init -> Evaluate -> Select -> Crossover -> Mutate -> Repeat
        Returns: best_chromosome, best_fitness, fitness_history
        """
        t0           = time.time()
        n_patients   = len(patients)
        n_ambulances = len(ambulance_list)

        if verbose:
            print(f"\n[GA] Starting Genetic Algorithm")
            print(f"     Patients   : {n_patients}")
            print(f"     Ambulances : {n_ambulances}")
            print(f"     Population : {self.pop_size}")
            print(f"     Generations: {self.max_generations}")
            print(f"     Mutation   : {self.mutation_rate}")

        population           = self._init_population(n_patients, n_ambulances)
        self.best_chromosome = population[0][:]
        self.best_fitness    = float('inf')
        self.fitness_history = []
        self.avg_history     = []

        for generation in range(self.max_generations):

            # Evaluate fitness
            fitness_scores = [
                self._fitness(chrom, patients, ambulance_list)
                for chrom in population
            ]

            gen_best_idx = min(range(len(population)), key=lambda i: fitness_scores[i])
            gen_best_fit = fitness_scores[gen_best_idx]
            gen_avg_fit  = sum(fitness_scores) / len(fitness_scores)

            if gen_best_fit < self.best_fitness:
                self.best_fitness    = gen_best_fit
                self.best_chromosome = population[gen_best_idx][:]

            self.fitness_history.append(gen_best_fit)
            self.avg_history.append(round(gen_avg_fit, 2))

            if verbose and (generation % 10 == 0 or generation == self.max_generations - 1):
                print(f"     Gen {generation+1:>3}/{self.max_generations}  "
                      f"Best Fitness: {gen_best_fit:.2f}  "
                      f"Avg: {gen_avg_fit:.2f}")

            # Build next generation
            new_population = []

            # Elitism: keep top 2 directly
            sorted_pop = sorted(range(len(population)), key=lambda i: fitness_scores[i])
            new_population.append(population[sorted_pop[0]][:])
            new_population.append(population[sorted_pop[1]][:])

            while len(new_population) < self.pop_size:
                p1 = self._tournament_select(population, fitness_scores)
                p2 = self._tournament_select(population, fitness_scores)
                c1, c2 = self._crossover(p1, p2)
                c1 = self._mutate(c1, n_ambulances)
                c2 = self._mutate(c2, n_ambulances)
                new_population.extend([c1, c2])

            population = new_population[:self.pop_size]

        elapsed = round(time.time() - t0, 4)
        if verbose:
            print(f"\n[GA] Complete! Best Fitness: {self.best_fitness:.2f} | Time: {elapsed}s")

        return self.best_chromosome, self.best_fitness, self.fitness_history

    # --- DECODE ---

    def decode_assignment(self, chromosome, patients, ambulance_ids, ambulance_list):
        """Converts chromosome into human-readable assignment dicts."""
        assignments = []
        for patient_idx, amb_idx in enumerate(chromosome):
            patient_pos = patients[patient_idx]
            amb_pos     = ambulance_list[amb_idx]
            dist        = manhattan(amb_pos, patient_pos)
            assignments.append({
                'patient_id':   patient_idx + 1,
                'patient_pos':  patient_pos,
                'ambulance_id': ambulance_ids[amb_idx],
                'amb_pos':      amb_pos,
                'distance':     dist,
                'eta_minutes':  dist * 2,
            })
        return assignments

    def print_results(self, assignments, best_fitness):
        """Prints optimal dispatch plan."""
        print(f"\n{'='*60}")
        print(f"  OPTIMAL AMBULANCE DISPATCH PLAN")
        print(f"{'='*60}")
        print(f"  Total Fitness Score : {best_fitness:.2f} (lower = better)")
        print(f"  {'Patient':<12} {'Position':<12} {'Ambulance':<12} {'Distance':<10} ETA")
        print(f"  {'-'*55}")
        for a in assignments:
            print(f"  Patient {a['patient_id']:<4} "
                  f"{str(a['patient_pos']):<12} "
                  f"{a['ambulance_id']:<12} "
                  f"{a['distance']:<10} "
                  f"~{a['eta_minutes']} min")
        print(f"{'='*60}\n")

    def print_convergence(self):
        """ASCII convergence chart of fitness over generations."""
        print("\n  GA Convergence (Best Fitness per Generation)")
        print("  " + "-" * 50)
        if not self.fitness_history:
            return
        max_f = max(self.fitness_history)
        min_f = min(self.fitness_history)
        rows  = 8
        for row in range(rows, -1, -1):
            threshold = min_f + (max_f - min_f) * row / rows
            line      = f"  {threshold:5.1f} |"
            for f in self.fitness_history[::max(1, len(self.fitness_history)//40)]:
                line += "#" if f <= threshold + (max_f - min_f) / rows else " "
            print(line)
        print("  " + " " * 8 + "-" * 42)
        print(f"  {'Gen 1':>14}" + " " * 25 + f"Gen {len(self.fitness_history)}")
        print()


# --- QUICK TEST ---

if __name__ == '__main__':
    random.seed(42)
    test_patients  = [(2, 3), (6, 7), (1, 5), (8, 2)]
    ambulance_ids  = list(AMBULANCES.keys())
    ambulance_list = [AMBULANCES[a]['pos'] for a in ambulance_ids]

    print("=" * 55)
    print("  GENETIC ALGORITHM - Ambulance Dispatch Test")
    print("=" * 55)
    print(f"  Patients   : {test_patients}")
    print(f"  Ambulances : {list(zip(ambulance_ids, ambulance_list))}")

    ga = GeneticAlgorithm(pop_size=50, max_generations=100,
                          mutation_rate=0.1, tournament_size=5)

    best_chrom, best_fit, history = ga.run(test_patients, ambulance_list)
    assignments = ga.decode_assignment(best_chrom, test_patients, ambulance_ids, ambulance_list)

    ga.print_results(assignments, best_fit)
    ga.print_convergence()
