import skfuzzy as fuzz
import numpy as np

class FuzzyClassifier:
    def __init__(self):
        pass

    def predict(self, W, x, y):
        w1, w2, w3, w4 = W

        universe = np.arange(0, 1.01, 0.01)

        # Definindo as funções de pertinencia dos antecedentes
        x1_short = fuzz.trimf(universe, [0., 0., w1])
        x1_middle = fuzz.trimf(universe, [0., w1, 1.0])
        x1_long = fuzz.trimf(universe, [w1, 1.0, 1.0])

        x2_short = fuzz.trimf(universe, [0., 0., w2])
        x2_middle = fuzz.trimf(universe, [0., w2, 1.0])
        x2_long = fuzz.trimf(universe, [w2, 1.0, 1.0])

        x3_short = fuzz.trimf(universe, [0., 0., w3])
        x3_middle = fuzz.trimf(universe, [0., w3, 1.0])
        x3_long = fuzz.trimf(universe, [w3, 1.0, 1.0])

        x4_short = fuzz.trimf(universe, [0., 0., w4])
        x4_middle = fuzz.trimf(universe, [0., w4, 1.0])
        x4_long = fuzz.trimf(universe, [w4, 1.0, 1.0])

        # Ativa as funções de pertinência com os inputs
        x1_short_x = fuzz.interp_membership(universe, x1_short, x[:, 0])
        x1_middle_x = fuzz.interp_membership(universe, x1_middle, x[:, 0])
        x1_long_x = fuzz.interp_membership(universe, x1_long, x[:, 0])

        print(x1_short_x, x1_short_x.shape)

        x2_short_x = fuzz.interp_membership(universe, x2_short, x[:, 1])
        x2_middle_x = fuzz.interp_membership(universe, x2_middle, x[:, 1])
        x2_long_x = fuzz.interp_membership(universe, x2_long, x[:, 1])

        x3_short_x = fuzz.interp_membership(universe, x3_short, x[:, 2])
        x3_middle_x = fuzz.interp_membership(universe, x3_middle, x[:, 2])
        x3_long_x = fuzz.interp_membership(universe, x3_long, x[:, 2])

        x4_short_x = fuzz.interp_membership(universe, x4_short, x[:, 3])
        x4_middle_x = fuzz.interp_membership(universe, x4_middle, x[:, 3])
        x4_long_x = fuzz.interp_membership(universe, x4_long, x[:, 3])

        # Aplica as regras fuzzy
        setosa = np.fmin(np.fmax(x3_short_x, x3_middle_x), x4_short_x)

        versicolor = np.fmax(
            np.fmin(np.fmin(np.fmin(np.fmax(x1_short_x, x1_long_x),
                    np.fmax(x2_middle_x, x2_long_x)), np.fmax(x3_middle_x, x3_long_x)), x4_middle_x),
            np.fmin(x1_middle_x, np.fmin(np.fmin(np.fmax(x2_long_x, x2_middle_x),
                    x3_middle_x), x4_middle_x)))

        virginica = np.fmin(np.fmin(np.fmax(x2_long_x, x2_middle_x), x3_long_x), x4_long_x)

        # O maior valor dentre as tres regras vai ser a classe predita
        y_ = np.argmax([setosa, versicolor, virginica], axis=0)

        return (y == y_).mean()
