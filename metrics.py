# metrics.py - the evaluation numbers used in the project
import numpy as np


def mae(true, pred):
    """Mean Absolute Error: average size of the error, in cycles."""
    return float(np.mean(np.abs(pred - true)))


def rmse(true, pred):
    """Root Mean Squared Error: like MAE but big mistakes count more."""
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def nasa_score(true, pred):
    """Scoring function of the PHM08 challenge. Predicting too LATE (pred > true) is punished more than too early,
    because a late prediction can mean a real engine failure."""
    d = pred - true
    score = np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)
    return float(np.sum(score))
