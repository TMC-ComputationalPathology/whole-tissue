"""Errors WHOLE raises: one base class, each subclass naming what went wrong."""

from __future__ import annotations

__all__ = ("ContractError", "MissingDependency", "WeightsError", "WholeError")


class WholeError(Exception):
    """Base class of every error WHOLE raises on purpose."""


class ContractError(WholeError, ValueError):
    """An input or state breaks a documented contract (shape, range, option)."""


class MissingDependency(WholeError, ImportError):
    """An optional dependency a requested feature needs is not installed."""


class WeightsError(WholeError):
    """A weights file is unknown, unreadable, or fails its SHA-256 check."""
