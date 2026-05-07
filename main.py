from src.fuzzy_classifier import FuzzyClassifier
from sklearn import datasets
from sklearn.preprocessing import MinMaxScaler

iris = datasets.load_iris()
y = iris.target
x = iris.data

scaler = MinMaxScaler()
scaler.fit(x)
x = scaler.transform(x)

fuzzy_classifier = FuzzyClassifier()
W = [0.5, 0.5, 0.5, 0.5]
result = fuzzy_classifier.predict(W, x, y)
print(result, 'oi')
