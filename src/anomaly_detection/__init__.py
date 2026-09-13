"""Detection of anomalous user activity in file-access logs.

The package is organised as a small batch pipeline:

    generate -> store (SQLite) -> features -> rules + IsolationForest -> report
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
