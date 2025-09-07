import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

class LinearRegressorGD:
    """
    Линейная регрессия с использованием Gradient Descent
    """

    def __init__(self, learning_rate=0.01, n_iter=1000):
        """
        Конструктор класса

        Параметры:
            learning_rate (float): Скорость обучения
            n_iter (int): Количество итераций градиентного спуска
        """
        np.random.seed(42)

        self.learning_rate = learning_rate
        self.n_iter = n_iter
        pass

    def get_loss_grad(self, X, y):
        return (2 / X.shape[0]) * X.T @ (self.predict(X) - y)

    def fit(self, X, y):
        """
        Обучение модели на обучающей выборке с использованием
        градиентного спуска

        Параметры:
            X (np.ndarray): Матрица признаков размера (n_samples, n_features)
            y (np.ndarray): Вектор таргета длины n_samples
        """
        y = y.ravel()
        X = np.hstack((np.ones((X.shape[0], 1)), X))
        self.w = np.zeros(X.shape[1])

        for _ in range(self.n_iter):
            self.w -= self.learning_rate * self.get_loss_grad(X, y)
        return self

    def predict(self, X):
        """
        Получение предсказаний обученной модели

        Параметры:
            X (np.ndarray): Матрица признаков

        Возвращает:
            np.ndarray: Предсказание для каждого элемента из X
        """
        if X.shape[1] != self.w.shape[0]:
            return np.hstack((np.ones((X.shape[0], 1)), X)) @ self.w
        return X @ self.w

    def get_params(self):
        """
        Возвращает обученные параметры модели
        """
        return self.w


class MLPRegressor:
    """
    Многослойный перцептрон (MLP) для задачи регрессии, использующий алгоритм
    обратного распространения ошибки
    """

    def __init__(self, hidden_layer_sizes=(100,), learning_rate=0.01, n_iter=100):
        """
        Конструктор класса

        Параметры:
            hidden_layer_sizes (tuple): Кортеж, определяющий архитектуру
        скрытых слоев. Например (100, 10) - два скрытых слоя, размером 100 и 10
        нейронов, соответственно
            learning_rate (float): Скорость обучения
            n_iter (int): Количество итераций градиентного спуска
        """

        np.random.seed(42)
        self.hidden_layer_sizes = hidden_layer_sizes
        self.learning_rate = learning_rate
        self.n_iter = n_iter

        self.A = []
        self.W = []

    def forward(self, X):
        """
        Реализация forward pass

        Параметры:
            X (np.ndarray): Матрица признаков размера (n_samples, n_features)

        Возвращает:
            np.ndarray: Предсказания модели
        """

        X = np.hstack((np.ones((X.shape[0], 1)), X))
        self.A = [X]
        for i in range(len(self.W)):
            A_layer = self.A[i] @ self.W[i]
            if i != len(self.W) - 1: A_layer = self.sigmoid(A_layer)
            A_layer = np.hstack((np.ones((A_layer.shape[0], 1)), A_layer))
            self.A.append(A_layer)

        return self.A[-1][:, 1:]

    def backward(self, X, y):
        """
        Реализация backward pass

        Возвращает:
            X (np.ndarray): Матрица признаков размера (n_samples, n_features)
            y (np.ndarray): Вектор таргета длины n_samples
        """
        n = X.shape[0]
        deltas = (self.A[-1] - y).T / n

        for i in reversed(range(len(self.W))):
            dW = -self.learning_rate * (deltas @ self.A[i]).T[:, 1:] 
            if i != 0: 
                deltas = (self.A[i] * (1 - self.A[i])).T * (self.W[i] @ (deltas[1:]))
            self.W[i] -= dW
        return (X, y)

    def sigmoid(self, Z):
        return 1 / (1 + np.exp(-Z))
    
    def fit(self, X, y):
        """
        Обучение модели

        Параметры:
            X (np.ndarray): Матрица признаков размера (n_samples, n_features)
            y (np.ndarray): Вектор таргета длины n_samples
        """
        layer_sizes = (X.shape[1], *self.hidden_layer_sizes, 1)
        self.W = [np.random.normal(0, 0.01, size=(layer_sizes[i - 1], layer_sizes[i])) for i in range(1, len(layer_sizes))] 
        self.W = [np.vstack((np.zeros((1, Wi.shape[1])), Wi)) for Wi in self.W]

        for _ in range(self.n_iter):
            self.forward(X)
            self.backward(X, y)

        return self

    def predict(self, X):
        """
        Получение предсказаний обученной модели

        Параметры:
            X (np.ndarray): Матрица признаков

        Возвращает:
            np.ndarray: Предсказание для каждого элемента из X
        """
        return self.forward(X)
    

diamonds_df = pd.read_csv('diamonds.csv')
features = ['carat', 'cut', 'color', 'clarity', 'depth', 'table', 'x', 'y', 'z']
target = ['price']

cut_transform = {'Fair': 0, 'Good': 1, 'Very Good': 2, 'Premium': 3, 'Ideal': 4}
clarity_transform = {'I1': 0, 'SI2': 1, 'SI1': 2, 'VS2': 3, 'VS1': 4, 'VVS2': 5, 'VVS1': 6, 'IF': 7}
color_transorm = {'D': 0, 'E': 1, 'F': 2, 'G': 3, 'H': 4, 'I': 5, 'J': 6}

diamonds_df['cut'] = diamonds_df['cut'].apply(lambda x: cut_transform.get(x))
diamonds_df['color'] = diamonds_df['color'].apply(lambda x: color_transorm.get(x))
diamonds_df['clarity'] = diamonds_df['clarity'].apply(lambda x: clarity_transform.get(x))

X = diamonds_df[features].copy().values
y = diamonds_df[target].values

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=47, test_size=0.3)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


reg = LinearRegressorGD().fit(X_train, y_train)
y_pred = reg.predict(X_test)
score1 = mean_squared_error(y_pred, y_test)

reg = MLPRegressor().fit(X_train, y_train)
y_pred = reg.predict(X_test)
score2 = mean_squared_error(y_pred, y_test)


print(score1)
print(score2)
