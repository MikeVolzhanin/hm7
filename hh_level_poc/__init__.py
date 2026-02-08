"""hh_level_poc package.

Proof-of-concept project for predicting developer level (junior/middle/senior)
from HH.ru resumes exported as a CSV.

The package is designed to work with large CSV files (e.g., ~700MB) via
chunked streaming training (HashingVectorizer + SGDClassifier).
"""

__all__ = ["__version__"]
__version__ = "0.1.0"
