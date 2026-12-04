
import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

def evaluate_model(y_test, predictions, baseline_mean):

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    baseline_predictions = np.full(
        len(y_test), baseline_mean
    )

    baseline_mae = mean_absolute_error(
        y_test, baseline_predictions
    )

    baseline_mse = mean_squared_error(
        y_test, baseline_predictions
    )

    baseline_rmse = np.sqrt(baseline_mse)

    baseline_r2 = r2_score(
        y_test, baseline_predictions
    )

    results = pd.DataFrame({
        "Model": ["Linear Regression", "Mean Baseline"],
        "MAE": [mae, baseline_mae],
        "MSE": [mse, baseline_mse],
        "RMSE": [rmse, baseline_rmse],
        "R2 Score": [r2, baseline_r2]
    })

    print("\nModel Evaluation:")
    print(results.to_string(index=False))

    results.to_csv("outputs/metrics.csv", index=False)

    return results
