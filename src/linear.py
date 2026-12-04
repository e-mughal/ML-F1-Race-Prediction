"""
linear.py

Linear regression (PyTorch, trained with SGD) that predicts each driver's finishing position.
"""

import torch
import torch.nn as nn

from features import FEATURES, TARGET

NAME = "Linear regression"

LEARNING_RATE = 0.01
EPOCHS = 1000

# L2 regularization strengths tried on the dev set
SETTINGS = [{"weight_decay": wd} for wd in [0, 0.001, 0.01, 0.1, 0.3, 1.0, 3.0]]


def to_tensor(df, mean, std):
    # fill missing values with the training mean, then normalize with training stats
    X = (df[FEATURES].fillna(mean) - mean) / std
    return torch.tensor(X.values, dtype=torch.float32)


def train(train_df, settings, seed):
    """Returns a function that scores drivers (lower = better finish)."""

    torch.manual_seed(seed)
    mean = train_df[FEATURES].mean()
    std = train_df[FEATURES].std().replace(0, 1).fillna(1)

    X = to_tensor(train_df, mean, std)
    y = torch.tensor(train_df[TARGET].values, dtype=torch.float32).unsqueeze(1)

    model = nn.Linear(X.shape[1], 1)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, weight_decay=settings["weight_decay"])

    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        loss = loss_fn(model(X), y)
        loss.backward()
        optimizer.step()

    def predict(d):
        with torch.no_grad():
            return model(to_tensor(d, mean, std)).squeeze(1).numpy()

    return predict
