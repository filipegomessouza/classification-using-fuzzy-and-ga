from typing import List, Tuple
import skfuzzy as fuzz
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import pandas as pd
import seaborn as sns

class FuzzyClassifier:
    def __init__(self):
        self.universe = np.arange(0, 1.01, 0.01)

    def predict(self, W: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
        membership_functions = self.membership_functions(W)
        membership_degrees = self.calculate_membership_degrees(W, x, membership_functions)
        setosa, versicolor, virginica = self.apply_fuzzy_rules(membership_degrees)

        return self.compute_accuracy(setosa, versicolor, virginica, y)

    def predict_classes(self, W: np.ndarray, x: np.ndarray) -> np.ndarray:
        membership_functions = self.membership_functions(W)
        membership_degrees = self.calculate_membership_degrees(W, x, membership_functions)
        setosa, versicolor, virginica = self.apply_fuzzy_rules(membership_degrees)

        # O maior grau de pertinência determina a classe prevista
        y_pred = np.argmax([setosa, versicolor, virginica], axis=0)

        return y_pred

    def compute_accuracy(self, setosa: np.ndarray, versicolor: np.ndarray, virginica: np.ndarray, y: np.ndarray) -> float:
        # O maior grau de pertinência determina a classe prevista
        y_pred = np.argmax([setosa, versicolor, virginica], axis=0)
        results: np.ndarray = y == y_pred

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

    def plot_membership_functions(self, W: np.ndarray, filename: str) -> None:
        membership_functions = self.membership_functions(W)

        x1_short, x1_middle, x1_long = membership_functions[0]
        x2_short, x2_middle, x2_long = membership_functions[1]
        x3_short, x3_middle, x3_long = membership_functions[2]
        x4_short, x4_middle, x4_long = membership_functions[3]

        plt.figure(figsize=(6, 15))
        fig, (ax0, ax1, ax2, ax3) = plt.subplots(nrows=4, figsize=(6, 15))

        ax0.plot(self.universe, x1_short, 'b', linewidth=1.5, label='short')
        ax0.plot(self.universe, x1_middle, 'g', linewidth=1.5, label='middle')
        ax0.plot(self.universe, x1_long, 'r', linewidth=1.5, label='long')
        ax0.set_title('Sepal length - x1')
        ax0.legend()

        ax1.plot(self.universe, x2_short, 'b', linewidth=1.5, label='short')
        ax1.plot(self.universe, x2_middle, 'g', linewidth=1.5, label='middle')
        ax1.plot(self.universe, x2_long, 'r', linewidth=1.5, label='long')
        ax1.set_title('Sepal width - x2')
        ax1.legend()

        ax2.plot(self.universe, x3_short, 'b', linewidth=1.5, label='short')
        ax2.plot(self.universe, x3_middle, 'g', linewidth=1.5, label='middle')
        ax2.plot(self.universe, x3_long, 'r', linewidth=1.5, label='long')
        ax2.set_title('Petal length - x3')
        ax2.legend()

        ax3.plot(self.universe, x4_short, 'b', linewidth=1.5, label='short')
        ax3.plot(self.universe, x4_middle, 'g', linewidth=1.5, label='middle')
        ax3.plot(self.universe, x4_long, 'r', linewidth=1.5, label='long')
        ax3.set_title('Petal width - x4')
        ax3.legend()

        plt.tight_layout()
        plt.savefig(filename, format='png')

    def plot_confusion_matrix(self, y: np.ndarray, y_pred: np.ndarray, filename: str) -> None:
        plt.figure(figsize=(8, 6))
        fig1, ax4 = plt.subplots()

        conf_mat = confusion_matrix(y, y_pred)
        df_cm = pd.DataFrame(conf_mat, index=['Setosa', 'Versicolor', 'Virginica'], columns=['Setosa', 'Versicolor', 'Virginica'])

        sns.heatmap(df_cm, annot=True)
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        plt.tight_layout()
        plt.savefig(filename, format='png')
