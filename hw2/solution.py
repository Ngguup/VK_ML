import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms
import numpy as np
import sys
from IPython.display import clear_output
import torch
import random
from torchvision.transforms.functional import affine
from torch.utils.data import ConcatDataset

class Noise:
    def __call__(self, tensor):
        return tensor + torch.randn(tensor.size()) * 0.1

class Shift:
    def __init__(self, max_shift=0):
        self.max_shift = max_shift

    def __call__(self, tensor):
        max_shift = self.max_shift
        hor = random.randint(-max_shift, max_shift)
        ver = random.randint(-max_shift, max_shift)
        return affine(tensor, angle=0, translate=(hor, ver), scale=1.0, shear=0, fill=-0.42421296)

class Rotate:
    def __call__(self, tensor):
        return affine(tensor, angle=random.randint(-15, 15), translate=(0, 0), scale=1.0, shear=0, fill=-0.42421296)


class Linear:
    def __init__(self, input_size, output_size):
        '''
        Creates weights and biases for linear layer.
        Dimention of inputs is *input_size*, of output: *output_size*.
        '''
        #### YOUR CODE HERE
        #### Create weights, initialize them with samples from N(0, 0.1).
        self.W = np.random.randn(input_size, output_size)*0.01
        self.b = np.zeros(output_size)

    def forward(self, X):
        '''
        Passes objects through this layer.
        X is np.array of size (N, input_size).
        Returns output of size (N, output_size).
        Hint: You may need to store X for backward pass
        '''
        self.X = X
        return X.dot(self.W)+self.b

    def backward(self, dLdy):
        '''
        1. Compute dLdw and dLdx.
        2. Store dLdw for step() call
        3. Return dLdx
        '''
        self.dLdW = self.X.T.dot(dLdy)
        self.dLdb = dLdy.sum(0)
        self.dLdx = dLdy.dot(self.W.T)
        return self.dLdx

    def step(self, learning_rate):
        '''
        1. Apply gradient dLdw to network:
        w <- w - learning_rate*dLdw
        '''
        self.W = self.W - learning_rate * self.dLdW
        self.b = self.b - learning_rate * self.dLdb

class Tanh:
    def __init__(self):
        pass

    def forward(self, X):
        '''
        Passes objects through this layer.
        X is np.array of size (N, d)
        '''
        self.t = 2. / (1 + np.exp(-2 * X)) - 1
        return self.t

    def backward(self, dLdy):
        '''
        1. Compute dLdx.
        2. Return dLdx
        '''
        return (1 - self.t * self.t) * dLdy

    def step(self, learning_rate):
        pass

class NLLLoss:
    def __init__(self):
        '''
        Applies Softmax operation to inputs and computes NLL loss
        '''
        pass

    def forward(self, X, y):
        '''
        Passes objects through this layer.
        X is np.array of size (N, C), where C is the number of classes
        y is np.array of size (N), contains correct labels
        '''
        self.p = np.exp(X)
        self.p /= self.p.sum(1, keepdims=True)
        self.y = np.zeros((X.shape[0], X.shape[1]))
        self.y[np.arange(X.shape[0]), y] = 1
        return -(np.log(self.p)*self.y).sum(1).mean(0)

    def backward(self):
        '''
        Note that here dLdy = 1 since L = y
        1. Compute dLdx
        2. Return dLdx
        '''
        return (self.p - self.y) / self.y.shape[0]


class NeuralNetwork:
    def __init__(self, modules):
        '''
        Constructs network with *modules* as its layers
        '''
        self.modules = modules

    def forward(self, X):
        y = X
        for i in range(len(self.modules)):
            y = self.modules[i].forward(y)
        return y

    def backward(self, dLdy):
        '''
        dLdy here is a gradient from loss function
        '''
        for i in range(len(self.modules))[::-1]:
            dLdy = self.modules[i].backward(dLdy)

    def step(self, learning_rate):
        for i in range(len(self.modules)):
            self.modules[i].step(learning_rate)


transform = transforms.Compose([
                       transforms.ToTensor(),
                       transforms.Normalize((0.1307,), (0.3081,))
                    ])
transform_rotate = transforms.Compose(transform.transforms + [Rotate()])
transform_shift = transforms.Compose(transform.transforms + [Shift(5)])
transform_noise = transforms.Compose(transform.transforms + [Noise()])


train_dataset = MNIST('.', train=True, download=True, transform=transform)
train_dataset_rotate = ConcatDataset([train_dataset, MNIST('.', train=True, download=True, transform=transform_rotate)])
train_dataset_shift = ConcatDataset([train_dataset, MNIST('.', train=True, download=True, transform=transform_shift)])
train_dataset_noise = ConcatDataset([train_dataset, MNIST('.', train=True, download=True, transform=transform_noise)])

test_dataset = MNIST('.', train=False, transform=transform)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

def train(network, epochs, learning_rate, plot=True,
          verbose=True, loss=None, train_dataset=train_dataset):
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    loss = loss or NLLLoss()
    train_loss_epochs = []
    test_loss_epochs = []
    train_accuracy_epochs = []
    test_accuracy_epochs = []
    try:
        for epoch in range(epochs):
            losses = []
            accuracies = []
            for X, y in train_loader:
                X = X.view(X.shape[0], -1).numpy()
                y = y.numpy()
                prediction = network.forward(X)
                loss_batch = loss.forward(prediction, y)
                losses.append(loss_batch)
                dLdx = loss.backward()
                network.backward(dLdx)
                network.step(learning_rate)
                accuracies.append((np.argmax(prediction, 1)==y).mean())
            train_loss_epochs.append(np.mean(losses))
            train_accuracy_epochs.append(np.mean(accuracies))
            losses = []
            accuracies = []
            for X, y in test_loader:
                X = X.view(X.shape[0], -1).numpy()
                y = y.numpy()
                prediction = network.forward(X)
                loss_batch = loss.forward(prediction, y)
                losses.append(loss_batch)
                accuracies.append((np.argmax(prediction, 1)==y).mean())
            test_loss_epochs.append(np.mean(losses))
            test_accuracy_epochs.append(np.mean(accuracies))
            clear_output(True)
            if verbose:
                sys.stdout.write('\rEpoch {0}... (Train/Test) NLL: {1:.3f}/{2:.3f}\tAccuracy: {3:.3f}/{4:.3f}'.format(
                            epoch, train_loss_epochs[-1], test_loss_epochs[-1],
                            train_accuracy_epochs[-1], test_accuracy_epochs[-1]))
        if plot:
            plt.figure(figsize=(12, 5))
            plt.subplot(1, 2, 1)
            plt.plot(train_loss_epochs, label='Train')
            plt.plot(test_loss_epochs, label='Test')
            plt.xlabel('Epochs', fontsize=16)
            plt.ylabel('Loss', fontsize=16)
            plt.legend(loc=0, fontsize=16)
            plt.grid('on')
            plt.subplot(1, 2, 2)
            plt.plot(train_accuracy_epochs, label='Train accuracy')
            plt.plot(test_accuracy_epochs, label='Test accuracy')
            plt.xlabel('Epochs', fontsize=16)
            plt.ylabel('Accuracy', fontsize=16)
            plt.legend(loc=0, fontsize=16)
            plt.grid('on')
            plt.show()
    except KeyboardInterrupt:
        pass
    return train_loss_epochs, \
           test_loss_epochs, \
           train_accuracy_epochs, \
           test_accuracy_epochs
     

network = NeuralNetwork([Linear(784, 100), Tanh(), Linear(100, 100), Tanh(), Linear(100, 10)])
_, ts, _, ts_ac = train(network, 10, 0.01, plot=False)

network = NeuralNetwork([Linear(784, 100), Tanh(), Linear(100, 100), Tanh(), Linear(100, 10)])
_, ts_r, _, ts_ac_r = train(network, 10, 0.01, plot=False, train_dataset=train_dataset_rotate)

network = NeuralNetwork([Linear(784, 100), Tanh(), Linear(100, 100), Tanh(), Linear(100, 10)])
_, ts_s, _, ts_ac_s = train(network, 10, 0.01, plot=False, train_dataset=train_dataset_shift)

network = NeuralNetwork([Linear(784, 100), Tanh(), Linear(100, 100), Tanh(), Linear(100, 10)])
_, ts_n, _, ts_ac_n = train(network, 10, 0.01, plot=False, train_dataset=train_dataset_noise)


plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.title('Loss')

plt.plot(ts, label='Original')
plt.plot(ts_r, label='Rotate')
plt.plot(ts_s, label='Shift')
plt.plot(ts_n, label='Noise')

plt.xlabel('Epochs', fontsize=16)
plt.ylabel('Loss', fontsize=16)
plt.legend(loc=0, fontsize=16)
plt.grid()
plt.subplot(1, 2, 2)
plt.title('Accuracy')

plt.plot(ts_ac, label='Original')
plt.plot(ts_ac_r, label='Rotate')
plt.plot(ts_ac_s, label='Shift')
plt.plot(ts_ac_n, label='Noise')

plt.xlabel('Epochs', fontsize=16)
plt.ylabel('Loss', fontsize=16)
plt.legend(loc=0, fontsize=16)
plt.grid()
plt.show()

print()
print("Accuracy:")
print("Original:", ts_ac[-1])
print("Rotate:", ts_ac_r[-1])
print("Shift:", ts_ac_s[-1])
print("Noise:", ts_ac_n[-1])

#~11:20


