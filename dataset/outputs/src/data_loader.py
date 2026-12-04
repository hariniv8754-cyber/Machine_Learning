
import pandas as pd

def load_data():
    data = pd.read_csv("dataset/students.csv")

    X = data.drop("final_score", axis=1)
    y = data["final_score"]

    return X, y

if __name__ == "__main__":
    X, y = load_data()

    print("Features:")
    print(X.head())

    print("\nTarget:")
    print(y.head())
