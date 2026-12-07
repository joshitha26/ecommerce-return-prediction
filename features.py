
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()
        X = X.drop(columns=["order_id"], errors="ignore")

        X.loc[
            X["actual_delivery_days"] < 0,
            "actual_delivery_days"
        ] = np.nan

        X["discount_percentage"] = (
            X["discount_amount_inr"] /
            X["original_price_inr"].replace(0, np.nan)
        ) * 100

        X["delivery_delay"] = (
            X["actual_delivery_days"] -
            X["promised_delivery_days"]
        )

        X["customer_return_frequency"] = (
            X["previous_returns"] /
            X["previous_orders"].replace(0, np.nan)
        )

        return X
