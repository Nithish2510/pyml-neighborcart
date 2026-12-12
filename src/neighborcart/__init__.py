"""Item-based recommendations with readable scoring explanations."""

from .engine import ItemKNNModel, Recommendation, fit

__all__ = ["ItemKNNModel", "Recommendation", "fit"]
__version__ = "1.0.0"
