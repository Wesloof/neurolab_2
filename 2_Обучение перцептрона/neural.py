import numpy as np

class Perceptron:
    def __init__(self, inputSize, hiddenSizes, outputSize):
        self.hiddenSizes = hiddenSizes if isinstance(hiddenSizes, list) else [hiddenSizes]
        self.n_layers = len(self.hiddenSizes)
        
        self.W = []

        prev_size = inputSize
        for h_size in self.hiddenSizes:
            W_layer = np.zeros((1 + prev_size, h_size))
            W_layer[0, :] = np.random.randint(0, 3, size=(h_size))
            W_layer[1:, :] = np.random.randint(-1, 2, size=(prev_size, h_size))
            self.W.append(W_layer)
            prev_size = h_size

        self.Wout = np.random.randint(0, 2, size=(1 + prev_size, outputSize)).astype(np.float64)
        
    def predict(self, Xp):
        hidden_outputs = []
        current_input = Xp

        for W_layer in self.W:
            hidden_predict = np.where((np.dot(current_input, W_layer[1:, :]) + W_layer[0, :]) >= 0.0, 1, -1).astype(np.float64)
            hidden_outputs.append(hidden_predict)
            current_input = hidden_predict

        out = np.where((np.dot(current_input, self.Wout[1:, :]) + self.Wout[0, :]) >= 0.0, 1, -1).astype(np.float64)
        return out, hidden_outputs

    def train(self, X, y, n_iter=5, eta=0.01):
        for i in range(n_iter):
            print(self.Wout.reshape(1, -1))
            for xi, target, j in zip(X, y, range(X.shape[0])):
                pr, hidden = self.predict(xi)
                last_hidden = hidden[-1] if hidden else xi
                self.Wout[1:] += ((eta * (target - pr)) * last_hidden).reshape(-1, 1)
                self.Wout[0] += eta * (target - pr)
        return self