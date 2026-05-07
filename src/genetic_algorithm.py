from src.fuzzy_classifier import FuzzyClassifier
from sko.GA import RCGA
import numpy as np

class GeneticAlgorithm(RCGA):
    MAX_ITERATIONS = 1000
    POPULATION_SIZE = 100
    MUTATION_PROBABILITY = 0.01
    MUTATION_MEAN = 0
    MUTATION_STD = 0.1

    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x
        self.y = y

        self.fuzzy_classifier = FuzzyClassifier()

        lower_bounds: np.ndarray = x.min(axis=0)
        upper_bounds: np.ndarray = x.max(axis=0)

        super().__init__(
            func=self.fitness,
            n_dim=x.shape[1],
            size_pop=self.POPULATION_SIZE,
            max_iter=self.MAX_ITERATIONS,
            prob_mut=self.MUTATION_PROBABILITY,
            lb=lower_bounds.tolist(),
            ub=upper_bounds.tolist(),
        )

        self.register('mutation', type(self).gaussian_mutation)
        self.register('crossover', type(self).arithmetic_crossover)

    def run(self, max_iter=None):
        self.best_x, self.best_y = super().run(max_iter)

        return self.best_x, -self.best_y

    def fitness(self, individual: np.ndarray) -> float:
        return -self.fuzzy_classifier.predict(individual, self.x, self.y)

    def gaussian_mutation(self):
        for i in range(self.size_pop):
            for j in range(self.n_dim):
                if np.random.random() <= self.prob_mut:
                    self.Chrom[i][j] += np.random.normal(self.MUTATION_MEAN, self.MUTATION_STD)
                    self.Chrom[i][j] = np.clip(self.Chrom[i][j], 0, 1)

        return self.Chrom

    def arithmetic_crossover(self):
        for i in range(0, self.size_pop, 2):
            if np.random.random() > self.prob_cros:
                continue

            alpha = np.random.random()

            child1 = alpha * self.Chrom[i] + (1 - alpha) * self.Chrom[i + 1]
            child2 = alpha * self.Chrom[i + 1] + (1 - alpha) * self.Chrom[i]

            self.Chrom[i] = np.clip(child1, 0, 1)
            self.Chrom[i + 1] = np.clip(child2, 0, 1)

        return self.Chrom
