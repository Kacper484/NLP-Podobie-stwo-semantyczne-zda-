# Importy
import numpy as np

from sklearn.metrics import mean_squared_error

from scipy.stats import pearsonr
from scipy.stats import spearmanr



def liczenie_metryk(y_prawdziwe, y_pred):
    corr_pearson, _ = pearsonr(y_prawdziwe, y_pred)
    corr_spearman, _ = spearmanr(y_prawdziwe, y_pred)
    mse = mean_squared_error(y_prawdziwe, y_pred)
    min_pred = min(y_pred)
    max_pred = max(y_pred)
    std_pred = np.std(y_pred)
    std_prawdziwe = np.std(y_prawdziwe)

    return {
        "pearsonr": corr_pearson,
        "spearmanr": corr_spearman,
        "mse": mse,
        "min_pred": min_pred,
        "max_pred": max_pred,
        "std_pred": std_pred,
        "std_prawdziwe": std_prawdziwe,
    }
