from typing import List, Optional, Dict, Union
import numpy as np
from src.genetic_algorithm import GeneticAlgorithm

class Runner:
    def __init__(self, x: np.ndarray, y: np.ndarray, run_times: int):
        self.x = x
        self.y = y
        self.run_times = run_times

        self._best_fitnesses: List[float] = []
        self._best_solutions: List[np.ndarray] = []
        self._genetic_algorithms: List[GeneticAlgorithm] = []
        self._best_idx: Optional[int] = None

    def run(self) -> None:
        for _ in range(self.run_times):
            genetic_algorithm = GeneticAlgorithm(self.x, self.y)
            best_solution, best_fitness = genetic_algorithm.run()

            self._best_fitnesses.append(best_fitness[0])
            self._best_solutions.append(best_solution)
            self._genetic_algorithms.append(genetic_algorithm)

        self._best_idx = int(np.argmax(self._best_fitnesses))

    def get_dataframe_row(self) -> Dict[str, Union[str, float]]:
        if self._best_idx is None:
            return {}

        return {
            'mean_fitness': float(np.mean(self._best_fitnesses)),
            'std_fitness': float(np.std(self._best_fitnesses)),
            'max_fitness': float(self._best_fitnesses[self._best_idx]),
        }

    def plot_membership_functions(self, filename: str) -> None:
        if self._best_idx is None:
            return

        best_genetic_algorithm = self._genetic_algorithms[self._best_idx]
        best_solution = self._best_solutions[self._best_idx]

        best_genetic_algorithm.fuzzy_classifier.plot_membership_functions(best_solution, filename)

    def plot_confusion_matrix(self, filename: str) -> None:
        if self._best_idx is None:
            return

        best_genetic_algorithm = self._genetic_algorithms[self._best_idx]
        best_solution = self._best_solutions[self._best_idx]
        y_pred = best_genetic_algorithm.fuzzy_classifier.predict_classes(best_solution, self.x)
        best_genetic_algorithm.fuzzy_classifier.plot_confusion_matrix(self.y, y_pred, filename)
