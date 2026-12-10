import sys
from pathlib import Path

import mlflow
import pandas as pd
from feast import FeatureStore

from promote_model import REGISTERED_MODEL_NAME
from train_optuna import FEATURE_COLS, MLFLOW_TRACKING_URI


def main():
    orders = pd.read_parquet(sys.argv[1])
    customer = orders['customer_id'].tolist()
    history = FEATURE_COLS[-4:]
    store = FeatureStore(repo_path=str(Path(__file__).resolve().parents[1] / 'feature_store'))
    online = store.get_online_features(
        features=[f'customer_activity_features:{name}' for name in history],
        entity_rows=[{'customer_id': value} for value in customer],
    ).to_df()
    for name in history:
        orders[name] = pd.to_numeric(online[name]).fillna(0).astype(float)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.pyfunc.load_model(f'models:/{REGISTERED_MODEL_NAME}@Champion')
    scores = model.predict(orders[FEATURE_COLS].astype(float))
    print(pd.DataFrame({'customer_id': customer, 'risk_score': scores}).to_string(index=False))


if __name__ == '__main__':
    main()
