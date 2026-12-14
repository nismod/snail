"""Warnings for the parts of the 0.6 API that 0.7 replaces"""

import warnings

#: The release that removes what 0.7 deprecates
REMOVED_IN = "0.8"


def deprecated(name: str, use: str):
    """Warn a caller of ``name`` that it is going, and what to use instead"""
    warnings.warn(
        f"{name} is deprecated and will be removed in snail {REMOVED_IN}: "
        f"use {use} instead",
        FutureWarning,
        # point at the caller of the deprecated function
        stacklevel=3,
    )
