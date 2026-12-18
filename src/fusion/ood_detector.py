"""
Out-of-Distribution (OOD) Detector for Multimodal Scam Detection (VISHGUARD - TF-ARF).

Implements the Penultimate Mahalanobis OOD Detector operating on intermediate
representations (e.g. 256-D AudioScamCNN penultimate layer).

Key capabilities:
  - Class-conditional centroid estimation (mu_0 for legitimate, mu_1 for scam).
  - Regularized tied covariance estimation via Ledoit-Wolf shrinkage.
  - Numerically stable precision matrix inversion and distance computation.
  - Distributional compatibility score D_audio in [0, 1].
  - OOD attenuation factor M_atten in [0, 1].
  - Threshold calibration strictly on validation data.
  - JSON serialization of reference parameters for reproducibility and deployment.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.covariance import LedoitWolf

logger = logging.getLogger("ood_detector")


class MahalanobisOODDetector:
    """
    Penultimate Mahalanobis distance OOD detector with Ledoit-Wolf shrinkage.
    """

    def __init__(
        self,
        target_fpr: float = 0.05,
        sigma_calib: Optional[float] = None,
        tau_ood: Optional[float] = None,
    ):
        """
        Initialize the detector.

        Args:
            target_fpr: Target false positive rate for threshold calibration (default 0.05 for 95% acceptance).
            sigma_calib: Optional calibration scale for exponential compatibility score.
            tau_ood: Optional pre-calibrated OOD distance threshold.
        """
        self.target_fpr = target_fpr
        self.sigma_calib = sigma_calib
        self.tau_ood = tau_ood

        # Fitted parameters
        self.mu_0: Optional[np.ndarray] = None  # Class 0 centroid (Legitimate)
        self.mu_1: Optional[np.ndarray] = None  # Class 1 centroid (Scam)
        self.precision_matrix: Optional[np.ndarray] = None  # Tied inverse covariance matrix
        self.covariance_matrix: Optional[np.ndarray] = None  # Tied covariance matrix
        self.shrinkage_factor: Optional[float] = None
        self.feature_dim: Optional[int] = None
        self.num_train_samples: Optional[int] = None
        self.class_counts: Optional[Dict[int, int]] = None
        self.is_fitted: bool = False

    def fit(
        self,
        embeddings: Union[np.ndarray, list],
        labels: Union[np.ndarray, list],
    ) -> "MahalanobisOODDetector":
        """
        Fit class-conditional centroids and regularized tied precision matrix on training embeddings.

        Args:
            embeddings: Array of shape (N, D) containing training embeddings.
            labels: Array of shape (N,) containing binary labels (0 or 1).

        Returns:
            self
        """
        X = np.asarray(embeddings, dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)

        if X.ndim != 2:
            raise ValueError(f"Embeddings must be 2D array of shape (N, D), got shape {X.shape}")
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(f"Labels must be 1D array of length N={len(X)}, got shape {y.shape}")

        N, D = X.shape
        self.feature_dim = D
        self.num_train_samples = N

        mask_0 = (y == 0)
        mask_1 = (y == 1)

        N_0 = int(np.sum(mask_0))
        N_1 = int(np.sum(mask_1))

        if N_0 == 0 or N_1 == 0:
            raise ValueError(f"Both classes must have at least one sample. Got N_0={N_0}, N_1={N_1}")

        self.class_counts = {0: N_0, 1: N_1}

        # 1. Class-conditional centroids
        self.mu_0 = np.mean(X[mask_0], axis=0)
        self.mu_1 = np.mean(X[mask_1], axis=0)

        # 2. Centered residuals for tied covariance estimation
        residuals = np.empty_like(X)
        residuals[mask_0] = X[mask_0] - self.mu_0
        residuals[mask_1] = X[mask_1] - self.mu_1

        # 3. Regularized tied covariance estimation with Ledoit-Wolf
        # assume_centered=True because residuals already have zero mean per class
        lw = LedoitWolf(assume_centered=True)
        lw.fit(residuals)

        self.covariance_matrix = lw.covariance_
        self.precision_matrix = lw.precision_
        self.shrinkage_factor = float(lw.shrinkage_)
        self.is_fitted = True

        logger.info(
            f"Fitted MahalanobisOODDetector on N={N} samples (D={D}). "
            f"Ledoit-Wolf shrinkage: {self.shrinkage_factor:.4f}"
        )
        return self

    def compute_distance(
        self,
        embeddings: Union[np.ndarray, list],
    ) -> np.ndarray:
        """
        Compute minimum Mahalanobis distance to training class centroids.

        M(z) = min_c sqrt( (z - mu_c)^T P (z - mu_c) )

        Args:
            embeddings: Array of shape (N, D) or (D,).

        Returns:
            1D array of distances of shape (N,).
        """
        if not self.is_fitted:
            raise RuntimeError("MahalanobisOODDetector must be fitted before computing distances.")

        X = np.asarray(embeddings, dtype=np.float64)
        single_vector = False
        if X.ndim == 1:
            X = X[np.newaxis, :]
            single_vector = True

        if X.shape[1] != self.feature_dim:
            raise ValueError(f"Expected feature dim {self.feature_dim}, got {X.shape[1]}")

        # Vectorized Mahalanobis distance calculation:
        # d_c^2 = sum( ( (X - mu_c) @ P ) * (X - mu_c), axis=1 )
        diff_0 = X - self.mu_0
        d0_sq = np.sum((diff_0 @ self.precision_matrix) * diff_0, axis=1)

        diff_1 = X - self.mu_1
        d1_sq = np.sum((diff_1 @ self.precision_matrix) * diff_1, axis=1)

        # Minimum squared distance across both classes
        min_d_sq = np.minimum(d0_sq, d1_sq)
        # Avoid negative values due to floating-point imprecision
        min_d_sq = np.maximum(min_d_sq, 0.0)
        distances = np.sqrt(min_d_sq)

        if single_vector:
            return distances[0]
        return distances

    def calibrate_threshold(
        self,
        val_embeddings: Union[np.ndarray, list],
        target_fpr: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Calibrate decision threshold tau_ood and scale sigma_calib using validation data.

        Strictly on validation set: defines tau_ood as the (1 - target_fpr) quantile
        of in-domain validation distances, ensuring (1 - target_fpr) true acceptance rate.

        Args:
            val_embeddings: Array of shape (N_val, D).
            target_fpr: Target false positive rate (defaults to self.target_fpr).

        Returns:
            Dictionary of calibration statistics.
        """
        if target_fpr is not None:
            self.target_fpr = target_fpr

        val_dists = self.compute_distance(val_embeddings)
        val_dists = np.asarray(val_dists, dtype=np.float64)

        # 95th percentile (for target_fpr = 0.05)
        percentile_val = (1.0 - self.target_fpr) * 100.0
        self.tau_ood = float(np.percentile(val_dists, percentile_val))

        # Calibrate sigma_calib such that D_audio(tau_ood) = 0.50:
        # exp(-tau^2 / (2 * sigma^2)) = 0.5 => sigma = tau / sqrt(2 * ln(2))
        self.sigma_calib = float(self.tau_ood / np.sqrt(2.0 * np.log(2.0)))

        mean_dist = float(np.mean(val_dists))
        median_dist = float(np.median(val_dists))
        std_dist = float(np.std(val_dists))
        max_dist = float(np.max(val_dists))
        min_dist = float(np.min(val_dists))

        calib_stats = {
            "num_val_samples": len(val_dists),
            "target_fpr": self.target_fpr,
            "tau_ood": round(self.tau_ood, 6),
            "sigma_calib": round(self.sigma_calib, 6),
            "mean_dist": round(mean_dist, 6),
            "median_dist": round(median_dist, 6),
            "std_dist": round(std_dist, 6),
            "min_dist": round(min_dist, 6),
            "max_dist": round(max_dist, 6),
        }

        logger.info(
            f"Calibrated OOD Detector on N={len(val_dists)} validation samples: "
            f"tau_ood={self.tau_ood:.4f}, sigma_calib={self.sigma_calib:.4f}"
        )
        return calib_stats

    def compute_compatibility_score(
        self,
        embeddings: Union[np.ndarray, list],
    ) -> Union[float, np.ndarray]:
        """
        Compute distributional compatibility score D_audio in [0.0, 1.0].

        D_audio = exp(-M(z)^2 / (2 * sigma_calib^2))

        Args:
            embeddings: Array of shape (N, D) or (D,).

        Returns:
            Scalar score or 1D array of scores in [0.0, 1.0].
        """
        if self.sigma_calib is None or self.sigma_calib <= 0:
            raise RuntimeError("Detector must be calibrated with calibrate_threshold before computing scores.")

        dists = self.compute_distance(embeddings)
        scores = np.exp(- (dists ** 2) / (2.0 * (self.sigma_calib ** 2)))
        return np.clip(scores, 0.0, 1.0)

    def compute_attenuation_factor(
        self,
        embeddings: Union[np.ndarray, list],
    ) -> Union[float, np.ndarray]:
        """
        Compute direct linear attenuation factor M_atten in [0.0, 1.0].

        M_atten = ReLU(1.0 - M(z) / tau_ood)

        Args:
            embeddings: Array of shape (N, D) or (D,).

        Returns:
            Scalar factor or 1D array of factors in [0.0, 1.0].
        """
        if self.tau_ood is None or self.tau_ood <= 0:
            raise RuntimeError("Detector must be calibrated with calibrate_threshold before computing attenuation.")

        dists = self.compute_distance(embeddings)
        attenuation = np.maximum(0.0, 1.0 - (dists / self.tau_ood))
        return np.clip(attenuation, 0.0, 1.0)

    def predict_ood(
        self,
        embeddings: Union[np.ndarray, list],
    ) -> Union[bool, np.ndarray]:
        """
        Classify whether samples are Out-of-Distribution (True if M > tau_ood).

        Args:
            embeddings: Array of shape (N, D) or (D,).

        Returns:
            Boolean or boolean array (True = OOD, False = In-Distribution).
        """
        if self.tau_ood is None:
            raise RuntimeError("Detector must be calibrated with calibrate_threshold before predicting OOD.")

        dists = self.compute_distance(embeddings)
        return dists > self.tau_ood

    def save_parameters(self, filepath: Union[str, Path]) -> None:
        """
        Save fitted and calibrated reference parameters to a JSON file.

        Args:
            filepath: Destination file path.
        """
        if not self.is_fitted:
            raise RuntimeError("Cannot save un-fitted detector parameters.")

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            "feature_dim": self.feature_dim,
            "num_train_samples": self.num_train_samples,
            "class_counts": self.class_counts,
            "shrinkage_factor": self.shrinkage_factor,
            "target_fpr": self.target_fpr,
            "tau_ood": self.tau_ood,
            "sigma_calib": self.sigma_calib,
            "mu_0": self.mu_0.tolist(),
            "mu_1": self.mu_1.tolist(),
            "precision_matrix": self.precision_matrix.tolist(),
            "covariance_matrix_diagonal": np.diag(self.covariance_matrix).tolist(),
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

        logger.info(f"Saved OOD reference parameters to {path}")

    @classmethod
    def load_parameters(cls, filepath: Union[str, Path]) -> "MahalanobisOODDetector":
        """
        Load detector parameters from a JSON file.

        Args:
            filepath: Path to the JSON parameters file.

        Returns:
            Instantiated and configured MahalanobisOODDetector.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Parameters file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        detector = cls(
            target_fpr=data.get("target_fpr", 0.05),
            sigma_calib=data.get("sigma_calib"),
            tau_ood=data.get("tau_ood"),
        )
        detector.feature_dim = data["feature_dim"]
        detector.num_train_samples = data["num_train_samples"]
        detector.class_counts = {int(k): v for k, v in data["class_counts"].items()}
        detector.shrinkage_factor = data["shrinkage_factor"]
        detector.mu_0 = np.asarray(data["mu_0"], dtype=np.float64)
        detector.mu_1 = np.asarray(data["mu_1"], dtype=np.float64)
        detector.precision_matrix = np.asarray(data["precision_matrix"], dtype=np.float64)
        detector.is_fitted = True

        logger.info(f"Loaded OOD detector parameters from {path} (D={detector.feature_dim})")
        return detector
