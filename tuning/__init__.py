"""Independent hyperparameter tuning for the Stage A methods (A1, A2, A3).

See ``docs/tuning.md``. Entry point: ``python -m tuning``.
"""

from .spaces import METHODS, OBJECTIVES, SECONDARY, SPACES

__all__ = ["METHODS", "OBJECTIVES", "SECONDARY", "SPACES"]
