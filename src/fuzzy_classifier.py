from typing import List, Tuple
import skfuzzy as fuzz
import numpy as np

class FuzzyClassifier:
    def __init__(self):
        self.universe = np.arange(0, 1.01, 0.01)

    def predict(self, W: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        membership_functions = self.membership_functions(W)
        membership_degrees = self.calculate_membership_degrees(W, x, membership_functions)
        setosa, versicolor, virginica = self.apply_fuzzy_rules(membership_degrees)

        return self.compute_accuracy(setosa, versicolor, virginica, y)

    def compute_accuracy(self, setosa: np.ndarray, versicolor: np.ndarray, virginica: np.ndarray, y: np.ndarray) -> float:
        # O maior grau de pertinência determina a classe prevista
        y_ = np.argmax([setosa, versicolor, virginica], axis=0)
        results: np.ndarray = y == y_

        return results.mean()

    def apply_fuzzy_rules(self, membership_degrees: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x1_short_x, x1_middle_x, x1_long_x = membership_degrees[0]
        x2_short_x, x2_middle_x, x2_long_x = membership_degrees[1]
        x3_short_x, x3_middle_x, x3_long_x = membership_degrees[2]
        x4_short_x, x4_middle_x, x4_long_x = membership_degrees[3]

        setosa = np.fmin(
            np.fmax(x3_short_x, x3_middle_x),
            x4_short_x,
        )

        versicolor = np.fmax(
            np.fmin(
                np.fmin(
                    np.fmin(
                        np.fmax(x1_short_x, x1_long_x),
                        np.fmax(x2_middle_x, x2_long_x),
                    ),
                    np.fmax(x3_middle_x, x3_long_x),
                ),
                x4_middle_x,
            ),
            np.fmin(
                x1_middle_x,
                np.fmin(
                    np.fmin(
                        np.fmax(x2_short_x, x2_middle_x),
                        x3_short_x,
                    ),
                    x4_long_x,
                ),
            ),
        )

        virginica = np.fmin(
            np.fmin(
                np.fmax(x2_short_x, x2_middle_x),
                x3_long_x,
            ),
            x4_long_x,
        )

        return setosa, versicolor, virginica

    def calculate_membership_degrees(self, W: np.ndarray, x: np.ndarray, membership_functions: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> list:
        x1_short, x1_middle, x1_long = membership_functions[0]
        x2_short, x2_middle, x2_long = membership_functions[1]
        x3_short, x3_middle, x3_long = membership_functions[2]
        x4_short, x4_middle, x4_long = membership_functions[3]

        # Cálculo do grau de pertinência dos inputs para cada função de pertinência
        x1_short_x = fuzz.interp_membership(self.universe, x1_short, x[:, 0])
        x1_middle_x = fuzz.interp_membership(self.universe, x1_middle, x[:, 0])
        x1_long_x = fuzz.interp_membership(self.universe, x1_long, x[:, 0])

        x2_short_x = fuzz.interp_membership(self.universe, x2_short, x[:, 1])
        x2_middle_x = fuzz.interp_membership(self.universe, x2_middle, x[:, 1])
        x2_long_x = fuzz.interp_membership(self.universe, x2_long, x[:, 1])

        x3_short_x = fuzz.interp_membership(self.universe, x3_short, x[:, 2])
        x3_middle_x = fuzz.interp_membership(self.universe, x3_middle, x[:, 2])
        x3_long_x = fuzz.interp_membership(self.universe, x3_long, x[:, 2])

        x4_short_x = fuzz.interp_membership(self.universe, x4_short, x[:, 3])
        x4_middle_x = fuzz.interp_membership(self.universe, x4_middle, x[:, 3])
        x4_long_x = fuzz.interp_membership(self.universe, x4_long, x[:, 3])

        return [
            (x1_short_x, x1_middle_x, x1_long_x),
            (x2_short_x, x2_middle_x, x2_long_x),
            (x3_short_x, x3_middle_x, x3_long_x),
            (x4_short_x, x4_middle_x, x4_long_x),
        ]

    def membership_functions(self, W: np.ndarray) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        w1, w2, w3, w4 = W

        # Funções de pertinência dos antecedentes
        x1_short: np.ndarray = fuzz.trimf(self.universe, [0., 0., w1])
        x1_middle: np.ndarray = fuzz.trimf(self.universe, [0., w1, 1.0])
        x1_long: np.ndarray = fuzz.trimf(self.universe, [w1, 1.0, 1.0])

        x2_short: np.ndarray = fuzz.trimf(self.universe, [0., 0., w2])
        x2_middle: np.ndarray = fuzz.trimf(self.universe, [0., w2, 1.0])
        x2_long: np.ndarray = fuzz.trimf(self.universe, [w2, 1.0, 1.0])

        x3_short: np.ndarray = fuzz.trimf(self.universe, [0., 0., w3])
        x3_middle: np.ndarray = fuzz.trimf(self.universe, [0., w3, 1.0])
        x3_long: np.ndarray = fuzz.trimf(self.universe, [w3, 1.0, 1.0])

        x4_short: np.ndarray = fuzz.trimf(self.universe, [0., 0., w4])
        x4_middle: np.ndarray = fuzz.trimf(self.universe, [0., w4, 1.0])
        x4_long: np.ndarray = fuzz.trimf(self.universe, [w4, 1.0, 1.0])

        return [
            (x1_short, x1_middle, x1_long),
            (x2_short, x2_middle, x2_long),
            (x3_short, x3_middle, x3_long),
            (x4_short, x4_middle, x4_long),
        ]
