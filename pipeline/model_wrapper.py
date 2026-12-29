"""
MLflow wrapper for Surprise models.

MLflow has no built-in support for Surprise. Wrapping the model as a "pyfunc"
lets the Model Registry load it like any other MLflow model:

    model = mlflow.pyfunc.load_model("models:/movie-rating-model/Production")
    model.predict(pd.DataFrame({"user_id": ["196"], "item_id": ["242"]}))
"""

import pickle
from pathlib import Path
from typing import Union

import mlflow
import numpy as np
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

SIGNATURE = ModelSignature(
    inputs=Schema([ColSpec("string", "user_id"), ColSpec("string", "item_id")]),
    outputs=Schema([ColSpec("double")]),
)

# Listed by hand: letting MLflow detect them loads the model in a new process
PIP_REQUIREMENTS = [
    "mlflow==2.9.2",
    "scikit-surprise==1.1.4",
    "numpy==1.26.2",
    "pandas==2.1.3",
    "setuptools<81",
]


class SurpriseModel(mlflow.pyfunc.PythonModel):
    """Load a pickled Surprise model and predict ratings from a DataFrame."""

    def load_context(self, context):
        """Load the pickled model stored with the MLflow model."""
        with open(context.artifacts["surprise_model"], "rb") as f:
            self.model = pickle.load(f)

    def predict(self, context, model_input):
        """Predict one rating per row of columns user_id and item_id."""
        return np.array([
            self.model.predict(user_id, item_id).est
            for user_id, item_id in zip(model_input["user_id"], model_input["item_id"])
        ])


def log_surprise_model(model_path: Union[str, Path], artifact_path: str = "model") -> None:
    """
    Log a pickled Surprise model to the active MLflow run.

    Args:
        model_path: Path to the pickled Surprise model
        artifact_path: Folder for the model inside the run
    """
    mlflow.pyfunc.log_model(
        artifact_path=artifact_path,
        python_model=SurpriseModel(),
        artifacts={"surprise_model": str(model_path)},
        code_path=[str(Path(__file__).resolve().parent)],
        signature=SIGNATURE,
        pip_requirements=PIP_REQUIREMENTS,
    )
