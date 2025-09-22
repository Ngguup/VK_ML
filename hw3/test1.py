import matplotlib.pyplot as plt
import numpy as np
import sklearn
import PIL
import torch
import torchvision
from matplotlib import cm

import warnings
warnings.filterwarnings('ignore')


import torch
import torch.nn.functional as F
import torchvision
import os
from torch import nn
from tqdm import tqdm
import numpy as np

transform = torchvision.transforms.Compose(
    [
        torchvision.transforms.ToTensor(),
        torchvision.transforms.Normalize((0.1307,), (0.3081,))
    ]
)

def seed_everything(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


seed_everything(42)

mnist_train = torchvision.datasets.MNIST(
    './mnist/',
    train=True,
    download=True,
    transform=transform
)

mnist_val = torchvision.datasets.MNIST(
    './mnist/',
    train=False,
    download=True,
    transform=transform
)

train_dataloader = torch.utils.data.DataLoader(mnist_train, batch_size=64, shuffle=True)
val_dataloader = torch.utils.data.DataLoader(mnist_val, batch_size=64, shuffle=True)

def train(model, optimizer, n_epochs=5):
    train_loss_epochs = []
    val_loss_epochs = []
    train_accuracy_epochs = []
    val_accuracy_epochs = []

    for epoch in range(n_epochs):
        # обучение
        train_loss = []
        train_accuracy = []
        for x_train, y_train in tqdm(train_dataloader):
            y_pred = model(x_train)
            loss = F.cross_entropy(y_pred, y_train)

            train_loss.append(loss.detach().numpy())
            train_accuracy.extend((torch.argmax(y_pred, dim=-1) == y_train).numpy().tolist())

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        train_loss_epochs.append(np.mean(train_loss))
        train_accuracy_epochs.append(np.mean(train_accuracy))

        # валидация
        if epoch % 2 == 0:
            val_loss = []
            val_accuracy = []
            with torch.no_grad():
                for x_val, y_val in tqdm(val_dataloader):
                    y_pred = model(x_val)
                    loss = F.cross_entropy(y_pred, y_val)
                    val_loss.append(loss.numpy())
                    val_accuracy.extend((torch.argmax(y_pred, dim=-1) == y_val).numpy().tolist())

            print(f'Epoch: {epoch}, loss: {np.mean(val_loss)}, accuracy: {np.mean(val_accuracy)}')

        val_loss_epochs.append(np.mean(val_loss))
        val_accuracy_epochs.append(np.mean(val_accuracy))

    return \
        train_loss_epochs, \
        val_loss_epochs, \
        train_accuracy_epochs, \
        val_accuracy_epochs


model = nn.Sequential(
    nn.Conv2d(in_channels=1, out_channels=10, kernel_size=5),  # grayscale
    nn.ReLU(),
    nn.MaxPool2d(kernel_size=4),   # сократим изображение в 4 раза по каждой из сторон
    nn.Flatten(),
    nn.Linear(6*6*10, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

tr, val, tr_ac, val_ac = train(model, optimizer)

# plt.figure(figsize=(12, 5))
# plt.subplot(1, 2, 1)
# plt.title('Loss')
# plt.plot(tr, label='Train')
# plt.xlabel('Epochs', fontsize=16)
# plt.ylabel('Loss', fontsize=16)
# plt.legend(loc=0, fontsize=16)
# plt.grid()
# plt.subplot(1, 2, 2)
# plt.title('Accuracy')
# plt.plot(tr_ac, label='Train')
# plt.xlabel('Epochs', fontsize=16)
# plt.ylabel('Loss', fontsize=16)
# plt.legend(loc=0, fontsize=16)
# plt.grid()
# plt.show()



