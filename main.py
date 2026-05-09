from src.runner import Runner
from sklearn import datasets
from sklearn.preprocessing import MinMaxScaler
import pandas as pd

RUN_TIMES = 10

scaler = MinMaxScaler()
iris = datasets.load_iris()

x = scaler.fit_transform(iris.data)
y = iris.target

runner = Runner(x, y, RUN_TIMES)

runner.run()
runner.plot_membership_functions('graphics/membership_functions.png')
runner.plot_confusion_matrix('graphics/confusion_matrix.png')
runner.plot_best_fitnesses('graphics/best_fitnesses.png')

result_dataframe = pd.DataFrame([runner.get_dataframe_row()])

print(result_dataframe)
