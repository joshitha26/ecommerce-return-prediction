import pandas as pd
import numpy as np
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)
from features import FeatureEngineer

def train_model():
    df = pd.read_csv("ecommerce_returns.csv")
    df = df.drop_duplicates()
    df = df.dropna(subset=["return_status"])

    X = df.drop(columns=["return_status"])
    y = df["return_status"].map({
        "Not Returned": 0,
        "Returned": 1
    })

    if y.isna().any():
        raise ValueError("Unexpected target labels found")

    numeric_features = [
        "original_price_inr",
        "discount_amount_inr",
        "paid_price_inr",
        "promised_delivery_days",
        "actual_delivery_days",
        "historical_customer_rating",
        "previous_orders",
        "previous_returns",
        "discount_percentage",
        "delivery_delay",
        "customer_return_frequency"
    ]

    categorical_features = [
        "product_category",
        "payment_method"
    ]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    }

    best_model = None
    best_f1 = -1

    for name, classifier in models.items():
        pipeline = Pipeline([
            ("features", FeatureEngineer()),
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(y_test, predictions)
        recall = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        auc = roc_auc_score(y_test, probabilities)

        print("\nModel:", name)
        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)
        print("ROC AUC:", auc)

        if f1 > best_f1:
            best_f1 = f1
            best_model = pipeline

    joblib.dump(best_model, "best_model.pkl")
    print("\nBest model saved successfully with proper modules")

if __name__ == "__main__":
    train_model()
