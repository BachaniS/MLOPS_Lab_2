import base64
import os
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
FEATURES = [
    "BALANCE",
    "PURCHASES",
    "PAYMENTS",
    "MINIMUM_PAYMENTS",
    "TENURE",
    "PURCHASES_TRX",
    "CASH_ADVANCE",
    "PRC_FULL_PAYMENT",
]
TARGET = "CREDIT_LIMIT"


def _encode_payload(obj) -> str:
    return base64.b64encode(pickle.dumps(obj)).decode("ascii")


def _decode_payload(payload: str):
    return pickle.loads(base64.b64decode(payload))


def load_data() -> str:
    """
    Load the raw CSV and return a base64 payload safe for XCom.
    """
    df = pd.read_csv(DATA_DIR / "file.csv")
    return _encode_payload(df)


def split_data(payload: str) -> str:
    """
    Decode the dataframe, select features/target, split, and return payload.
    """
    df = _decode_payload(payload)

    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.dropna(subset=required)
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    return _encode_payload(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        }
    )


def build_save_model(payload: str, filename: str) -> dict:
    """
    Train a regression model to predict CREDIT_LIMIT and save it.
    Returns JSON-safe metrics and the saved model path.
    """
    data = _decode_payload(payload)
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=300,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds, squared=False)
    r2 = r2_score(y_test, preds)

    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = MODEL_DIR / filename
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    return {
        "model_path": str(model_path),
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


def predict_credit_limit(model_info: dict) -> dict:
    """
    Load the saved model and predict CREDIT_LIMIT for test.csv.
    """
    model_path = model_info.get("model_path", str(MODEL_DIR / "model.sav"))
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    missing = [col for col in FEATURES if col not in test_df.columns]
    for col in missing:
        test_df[col] = None
    test_features = test_df[FEATURES]
    pred = model.predict(test_features)[0]

    actual = test_df[TARGET].iloc[0] if TARGET in test_df.columns else None

    return {
        "prediction": float(pred),
        "actual": float(actual) if actual is not None else None,
        "mae": float(model_info.get("mae", 0.0)),
        "rmse": float(model_info.get("rmse", 0.0)),
        "r2": float(model_info.get("r2", 0.0)),
    }
