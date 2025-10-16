import os
import sys
import warnings
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import ElasticNet
import mlflow
import dagshub
import joblib

# =============================
#  DAGsHub + MLflow Connection
# =============================
dagshub.init(repo_owner='Jaym009', repo_name='mlflowexperiments', mlflow=True)

# =============================
#  Helper function for metrics
# =============================
def eval_metrics(actual, pred):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = mean_absolute_error(actual, pred)
    r2 = r2_score(actual, pred)
    return rmse, mae, r2


# =============================
#  Main Training Script
# =============================
if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # 1️⃣ Load dataset
    csv_url = "https://raw.githubusercontent.com/mlflow/mlflow/master/tests/datasets/winequality-red.csv"
    data = pd.read_csv(csv_url, sep=";")

    # 2️⃣ Split data
    train, test = train_test_split(data)
    train_x = train.drop(["quality"], axis=1)
    test_x = test.drop(["quality"], axis=1)
    train_y = train["quality"]
    test_y = test["quality"]

    # 3️⃣ Model parameters (you can pass via sys.argv)
    alpha = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5
    l1_ratio = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5

    # 4️⃣ Start MLflow run
    with mlflow.start_run():
        model = ElasticNet(alpha=alpha, l1_ratio=l1_ratio, random_state=42)
        model.fit(train_x, train_y)
        predictions = model.predict(test_x)

        rmse, mae, r2 = eval_metrics(test_y, predictions)

        print(f"\nElasticNet model (alpha={alpha}, l1_ratio={l1_ratio})")
        print(f"  RMSE: {rmse}")
        print(f"  MAE: {mae}")
        print(f"  R2: {r2}\n")

        # 5️⃣ Log metrics + parameters
        mlflow.log_param("alpha", alpha)
        mlflow.log_param("l1_ratio", l1_ratio)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("r2", r2)

        # 6️⃣ Save model locally + log artifact
        os.makedirs("artifacts", exist_ok=True)
        model_path = "artifacts/elasticnet_model.pkl"
        joblib.dump(model, model_path)

        # Logs model file in DAGsHub → Artifacts tab
        mlflow.log_artifact(model_path, artifact_path="model")

        print("✅ Model trained and logged successfully to DAGsHub")
