
import os
import pandas as pd

from src.data_loader import load_data
from src.train_model import train_model
from src.evaluate import evaluate_model
from src.visualize import plot_results

os.makedirs("outputs", exist_ok=True)

X, y = load_data()

print("Dataset Loaded Successfully")
print("Features:", list(X.columns))
print("Target: final_score")

model, X_test, y_test, predictions, baseline_mean = train_model(X, y)

print("\nModel Training Completed")

results = evaluate_model(
    y_test, predictions, baseline_mean
)

prediction_data = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": predictions
})

prediction_data.to_csv(
    "outputs/predictions.csv", index=False
)

plot_results(y_test, predictions)

print("\nAll Results Saved Successfully")
