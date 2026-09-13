"""Test package marker: makes ``tests.conftest`` importable from test modules.

Without it a bare ``pytest`` invocation fails to collect, because only
``python -m pytest`` puts the project root on sys.path.
"""
