"""
Utility functions for array operations.
"""

from typing import Sequence

import numpy as np
import typing as tp


def convert_bool_to_on_off(value: bool) -> tp.Literal["On", "Off"]:
    return "On" if value else "Off"


def compute_bounding_box(
    mask: np.ndarray,
    margin: int | Sequence[int] | None = None,
) -> np.ndarray:
    """
    Compute bounding box of non-zero region in a mask.

    Args:
        mask: Binary or labeled mask array (any dimension).
        margin: Padding to add around the bounding box.
            - int: same margin for all dimensions
            - Sequence[int]: per-dimension margin
            - None: no margin

    Returns:
        Array of shape (ndim, 2) with [min, max] indices for each dimension.
        Use as: mask[bbox[0,0]:bbox[0,1]+1, bbox[1,0]:bbox[1,1]+1, ...]

    Example:
        >>> mask = np.zeros((100, 100, 100))
        >>> mask[20:40, 30:50, 10:60] = 1
        >>> bbox = compute_bounding_box(mask)
        >>> print(bbox)  # [[20, 39], [30, 49], [10, 59]]
    """
    # Find non-zero indices
    nonzero_coords = np.argwhere(mask > 0)

    if len(nonzero_coords) == 0:
        # Return empty bbox if mask is all zeros
        return np.zeros((mask.ndim, 2), dtype=int)

    # Compute min/max for each dimension
    min_coords = nonzero_coords.min(axis=0)
    max_coords = nonzero_coords.max(axis=0)

    # Handle margin
    if margin is None:
        margins = np.zeros(mask.ndim, dtype=int)
    elif isinstance(margin, int):
        margins = np.full(mask.ndim, margin, dtype=int)
    else:
        margins = np.array(margin, dtype=int)
        if len(margins) != mask.ndim:
            raise ValueError(
                f"Margin length {len(margins)} doesn't match mask dimensions {mask.ndim}"
            )

    # Apply margin with bounds checking
    bbox = np.stack([
        np.maximum(min_coords - margins, 0),
        np.minimum(max_coords + margins, np.array(mask.shape) - 1)
    ], axis=1)

    return bbox
