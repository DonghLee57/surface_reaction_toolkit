"""Shared test setup.

This file puts ``tests/`` on ``sys.path`` (pytest's default import mode does
that for a conftest's directory), so test modules in any subdirectory import
the surfaces they share, such as ``muller_brown``.
"""
