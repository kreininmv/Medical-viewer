"""
Medical image I/O utilities.

This module provides functions for reading medical imaging formats
including DICOM series, NRRD, NIfTI, and numpy files.
"""

from .dicom_reader import read_volume, read_volume_with_metadata

__all__ = [
    "read_volume",
    "read_volume_with_metadata",
]
