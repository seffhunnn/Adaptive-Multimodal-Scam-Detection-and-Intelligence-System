"""
Services package for ML inference and feature processing.
"""
from backend.services.model_loader import get_model_container, ModelContainer

__all__ = [
    "get_model_container",
    "ModelContainer",
]

