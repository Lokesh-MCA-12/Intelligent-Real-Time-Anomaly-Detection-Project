"""
=============================================================================
FILE: config.py
PROJECT: Intelligent Real-Time Anomaly Detection Platform
DESCRIPTION:
    Central configuration and lifecycle helper for MLflow tracking, experiment
    management, and Model Registry staging transitions.
    
    Provides utility methods to:
        1. Initialize MLflow tracking URI and experiments gracefully.
        2. Fetch active production models or champion candidates.
        3. Transition registered models between stages (Staging, Production).
        4. Log custom dataset metadata and system resource tags.

PREREQUISITES:
    pip install mlflow>=2.0.0

ENVIRONMENT VARIABLES:
    MLFLOW_TRACKING_URI   — default: http://localhost:5000
    MLFLOW_EXPERIMENT_NAME— default: anomaly-detection
    MODEL_REGISTRY_NAME   — default: HybridAnomalyDetector
=============================================================================
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger("mlflow_config")


class MLflowConfigManager:
    """
    Configuration and lifecycle manager for the MLflow tracking ecosystem.
    
    Coordinates tracking server connections, handles safe initialization of
    experiments, and coordinates staging transitions for model CI/CD.
    """

    def __init__(self) -> None:
        """Initialize configuration parameters from environment variables."""
        self.tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        self.experiment_name: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "anomaly-detection")
        self.model_name: str = os.getenv("MODEL_REGISTRY_NAME", "HybridAnomalyDetector")
        
        # Configure local runs database fallback if tracking server is offline
        self.local_fallback_db: Path = Path("./mlruns")
        
    def setup_mlflow(self) -> bool:
        """
        Configure the global MLflow tracking client connection.
        
        Attempts to bind to the remote tracking server; if unreachable,
        falls back to logging metadata to the local filesystem registry.
        
        Returns:
            bool: True if remote tracking server is successfully configured,
                  False if using local fallback.
        """
        logger.info("Initializing MLflow Connection: %s", self.tracking_uri)
        mlflow.set_tracking_uri(self.tracking_uri)
        
        # Check connection status by querying available experiments
        try:
            client = MlflowClient(tracking_uri=self.tracking_uri)
            # Fetch a simple metadata property to test the connection
            client.search_experiments(max_results=1)
            logger.info("Successfully connected to MLflow Tracking Server.")
            connection_ok = True
        except Exception as exc:
            logger.warning(
                "Unable to connect to MLflow remote server at %s: %s. "
                "Falling back to local file registry: %s",
                self.tracking_uri, exc, self.local_fallback_db.resolve()
            )
            mlflow.set_tracking_uri(f"file://{self.local_fallback_db.resolve()}")
            connection_ok = False

        # Ensure experiment exists
        try:
            mlflow.set_experiment(self.experiment_name)
            logger.info("Active MLflow Experiment set to: '%s'", self.experiment_name)
        except Exception as exc:
            logger.error("Failed to initialize MLflow experiment: %s", exc)
            
        return connection_ok

    def get_client(self) -> MlflowClient:
        """
        Create and return an authenticated MlflowClient instance.

        Returns:
            MlflowClient: Bound to active tracking URI.
        """
        return MlflowClient(tracking_uri=mlflow.get_tracking_uri())

    def get_latest_model_version(self, stage: str = "Production") -> str | None:
        """
        Fetch the active run version for a model in a specified stage.

        Args:
            stage: The registry stage, e.g., 'Production', 'Staging', or 'None'.

        Returns:
            str: Version identifier (e.g., '3') or None if no version is in stage.
        """
        client = self.get_client()
        try:
            versions = client.get_latest_versions(self.model_name, stages=[stage])
            if versions:
                latest_v = versions[0]
                logger.info(
                    "Latest '%s' version of model '%s': v%s (run_id: %s)",
                    stage, self.model_name, latest_v.version, latest_v.run_id
                )
                return latest_v.version
            logger.info("No registered model version found in stage '%s'.", stage)
            return None
        except MlflowException as exc:
            logger.warning("Could not query model registry for latest version: %s", exc)
            return None

    def promote_model_to_stage(self, version: str, stage: str = "Production", archive_existing: bool = True) -> bool:
        """
        Transition a registered model version to a target stage.

        Args:
            version:          Model version number string (e.g., '1').
            stage:            Target stage ('Production', 'Staging', 'Archived').
            archive_existing: If True, moves other models in that stage to 'Archived'.

        Returns:
            bool: True on successful transition, False otherwise.
        """
        client = self.get_client()
        try:
            logger.info(
                "Transitioning model '%s' v%s to stage '%s' (archive_existing=%s) ...",
                self.model_name, version, stage, archive_existing
            )
            client.transition_model_version_stage(
                name=self.model_name,
                version=version,
                stage=stage,
                archive_existing_versions=archive_existing
            )
            logger.info("Model v%s successfully promoted to '%s'.", version, stage)
            return True
        except MlflowException as exc:
            logger.error("Failed model staging transition: %s", exc)
            return False


def get_mlflow_env_tags() -> dict[str, str]:
    """
    Generate custom tracking tags representing the execution context.

    Returns:
        Dictionary of MLflow system run tags.
    """
    import socket
    import platform
    return {
        "system.hostname": socket.gethostname(),
        "system.os": platform.system(),
        "system.release": platform.release(),
        "system.python_version": platform.python_version(),
        "project.framework": "PyTorch + Scikit-Learn Hybrid",
        "project.origin": "brain-compaction-resumption",
    }


def main() -> None:
    """Verify configuration setup when called directly as a CLI script."""
    logger.info("=" * 60)
    logger.info("   Intelligent Real-Time Anomaly Detection — MLflow Diagnostics")
    logger.info("=" * 60)
    
    manager = MLflowConfigManager()
    remote_active = manager.setup_mlflow()
    
    logger.info("Tracking URI      : %s", mlflow.get_tracking_uri())
    logger.info("Experiment Name   : %s", manager.experiment_name)
    logger.info("Model Registry    : %s", manager.model_name)
    logger.info("Remote Server Connected: %s", remote_active)
    
    latest_prod = manager.get_latest_model_version("Production")
    latest_stage = manager.get_latest_model_version("Staging")
    
    logger.info("Production Version : %s", latest_prod or "None")
    logger.info("Staging Version    : %s", latest_stage or "None")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
