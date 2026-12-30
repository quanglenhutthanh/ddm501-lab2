"""Logging setup for the command line scripts. Airflow configures its own logging."""

import logging


def configure_logging() -> None:
    """
    Show INFO messages of this project.

    The levels are set on the project's own loggers, because MLflow resets the
    root logger to WARNING when it creates a SQLite database.
    """
    logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for name in ("pipeline", "experiments", "__main__"):
        logging.getLogger(name).setLevel(logging.INFO)
