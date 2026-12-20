"""
Multilayer Perceptron (MLP) in PyTorch.

    input -> [Linear + ReLU] x hidden layers -> Linear -> Softmax,   loss = cross-entropy
    optimiser = mini-batch SGD with momentum

For federated learning a model is handled as ONE flat parameter vector:
a client "update" is a vector, and the server aggregates vectors with FedAvg or the median.
"""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(max(1, min(4, torch.get_num_threads())))


def parse_hidden(text):
    try:
        sizes = [int(s) for s in str(text).split(",") if s.strip()]
    except ValueError:
        sizes = []
    if not sizes or len(sizes) > 4 or any(n < 1 or n > 512 for n in sizes):
        raise ValueError("Hidden layers must look like '64,32' (1-4 layers, each 1-512 units).")
    return sizes


def build_mlp(n_inputs, hidden, n_classes, seed):
    torch.manual_seed(seed)  # same seed -> same initial global model for every method
    layers, prev = [], n_inputs
    for h in parse_hidden(hidden):
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers.append(nn.Linear(prev, n_classes))
    model = nn.Sequential(*layers)
    for m in model:
        if isinstance(m, nn.Linear):  # He initialisation (good for ReLU)
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            nn.init.zeros_(m.bias)
    return model


def get_flat(model):
    return nn.utils.parameters_to_vector(model.parameters()).detach().clone()


def set_flat(model, flat):
    nn.utils.vector_to_parameters(flat, model.parameters())


def n_params(model):
    return sum(p.numel() for p in model.parameters())


def train_local(model, X, y, epochs, lr, batch_size, seed, momentum=0.9):
    """LocalTrain(w, D_k): a few epochs of mini-batch SGD. Returns the mean loss of each epoch."""
    X, y = torch.as_tensor(X), torch.as_tensor(y)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(int(seed))
    model.train()
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(y), generator=gen)
        total = 0.0
        for start in range(0, len(y), batch_size):
            idx = order[start:start + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X[idx]), y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # keeps SGD stable on heavy-tailed data
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(y))
    return losses


@torch.no_grad()
def predict_proba(model, X):
    model.eval()
    return torch.softmax(model(torch.as_tensor(X)), dim=1).numpy()


@torch.no_grad()
def eval_loss(model, X, y):
    model.eval()
    return float(nn.functional.cross_entropy(model(torch.as_tensor(X)), torch.as_tensor(y)).item())


def predict(model, X):
    return np.argmax(predict_proba(model, X), axis=1)
