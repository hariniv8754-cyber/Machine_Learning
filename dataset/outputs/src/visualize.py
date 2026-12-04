
import matplotlib.pyplot as plt

def plot_results(y_test, predictions):

    plt.figure(figsize=(8, 5))

    plt.scatter(
        y_test, predictions,
        label="Predicted Values"
    )

    minimum = min(y_test.min(), predictions.min())
    maximum = max(y_test.max(), predictions.max())

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
        label="Perfect Prediction"
    )

    plt.xlabel("Actual Final Score")
    plt.ylabel("Predicted Final Score")

    plt.title("Actual vs Predicted Student Scores")

    plt.legend()
    plt.grid(True)

    plt.savefig("outputs/actual_vs_predicted.png")

    plt.show()
