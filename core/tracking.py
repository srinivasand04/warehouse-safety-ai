"""Experiment tracking with MLflow (optional).

Runs go to a local SQLite file (mlflow.db, gitignored) unless MLFLOW_TRACKING_URI is set.
Without mlflow installed this is a no-op, so training never depends on it.

    pip install -e ".[mlops]"
    mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://localhost:5000
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from core.config import PROJECT_ROOT

logger = logging.getLogger(__name__)


def log_run(
    experiment: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, float],
    artifacts: Iterable[Path] = (),
    run_name: str | None = None,
) -> str | None:
    """Record one finished run. Returns the run id, or None when MLflow is not installed."""
    try:
        import mlflow
    except ImportError:
        logger.info("mlflow not installed: run not tracked (pip install -e .[mlops])")
        return None
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    local = uri is None
    mlflow.set_tracking_uri(uri or f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(experiment) is None:
        store = (PROJECT_ROOT / "mlartifacts").as_uri() if local else None
        mlflow.create_experiment(experiment, artifact_location=store)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(dict(params))
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        for path in artifacts:
            mlflow.log_artifact(str(path))
    return run.info.run_id
