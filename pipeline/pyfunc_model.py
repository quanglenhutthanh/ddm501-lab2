"""
MLflow wrapper for Surprise models.

MLflow has no built-in support for Surprise, so the model is packaged as a
generic Python function that takes a table of user_id and movie_id.
"""

import pickle

import mlflow.pyfunc
import pandas as pd

MODEL_ARTIFACT = "surprise_model"


class SurpriseRatingModel(mlflow.pyfunc.PythonModel):
    """Predicts ratings for the user-movie pairs of a DataFrame."""

    def load_context(self, context):
        """Load the Surprise model. MLflow requires the argument name 'context'."""
        with open(context.artifacts[MODEL_ARTIFACT], "rb") as f:
            self.model = pickle.load(f)

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.Series:
        """Return one rating per row. Unknown users and movies get average ratings."""
        pairs = model_input[["user_id", "movie_id"]].astype(str)
        return pd.Series(
            [self.model.predict(user, movie).est for user, movie in pairs.itertuples(index=False)],
            index=model_input.index,
            name="predicted_rating",
            dtype=float,
        )
