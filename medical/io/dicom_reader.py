"""
Medical volume reader utilities.

Provides functionality to load medical imaging data from various formats
including DICOM directories, single DICOM files, NRRD, NIfTI, and numpy files.
"""

from pathlib import Path
from typing import Union, Optional, List

import numpy as np
import SimpleITK as sitk


# Supported medical imaging formats (handled by SimpleITK)
_MEDICAL_EXTENSIONS = {".nrrd", ".nii", ".nii.gz", ".dcm", ".dicom"}

# Numpy formats
_NUMPY_EXTENSIONS = {".npy", ".npz"}


def _is_numpy_file(path: str) -> bool:
    """Check if path is a numpy file."""
    return path.endswith(".npy") or path.endswith(".npz")


def _is_medical_file(path: str) -> bool:
    """Check if path is a medical imaging file (not numpy, not directory)."""
    path_lower = path.lower()
    return any(path_lower.endswith(ext) for ext in _MEDICAL_EXTENSIONS)


def _load_numpy_array(path: str, key: Optional[str] = None) -> np.ndarray:
    """
    Load a numpy array from .npy or .npz file.

    Args:
        path: Path to .npy or .npz file.
        key: For .npz files, the key to load. If None, loads the first array.

    Returns:
        Loaded numpy array.
    """
    if path.endswith(".npy"):
        return np.load(path)
    
    # .npz file
    data = np.load(path)
    if key is not None:
        return data[key]
    
    keys = list(data.keys())
    if not keys:
        raise ValueError(f"Empty .npz file: {path}")
    return data[keys[0]]


def _get_dicom_files_from_directory(
    directory: str,
    series_id: Optional[str] = None,
    search_recursively: bool = True,
) -> List[str]:
    """
    Retrieve DICOM file paths from a directory.

    Args:
        directory: Path to directory containing DICOM files.
        series_id: Optional specific series UID to filter by.
        search_recursively: Whether to search subdirectories.

    Returns:
        List of file paths for the DICOM series.
    """
    if series_id is not None:
        return list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
            directory, series_id, recursive=search_recursively
        ))

    return list(sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
        directory, recursive=search_recursively
    ))


def _load_image_from_path(
    filepath: Union[str, List[str]],
    series_id: Optional[str] = None,
) -> sitk.Image:
    """
    Load a SimpleITK image from file path(s).

    Handles directories (DICOM series), single files, and file lists.

    Args:
        filepath: Path to file/directory or list of file paths.
        series_id: Optional series UID for DICOM directories.

    Returns:
        Loaded SimpleITK Image object.

    Raises:
        ValueError: If path doesn't exist or format is unsupported.
    """
    if isinstance(filepath, list):
        return sitk.ReadImage(filepath)

    path_obj = Path(filepath)

    if path_obj.is_dir():
        # Load DICOM series from directory
        dicom_files = _get_dicom_files_from_directory(
            str(path_obj), series_id, search_recursively=True
        )
        if not dicom_files:
            raise ValueError(f"No DICOM files found in directory: {filepath}")

        # Check if it's a single enhanced/multiframe DICOM
        if len(dicom_files) == 1:
            return sitk.ReadImage(dicom_files[0])
        return sitk.ReadImage(dicom_files)
    elif path_obj.is_file():
        # Single file (DICOM, NRRD, NIfTI, etc.)
        return sitk.ReadImage(str(path_obj))
    else:
        raise ValueError(f"Path does not exist: {filepath}")


def _reorient_image(
    image: sitk.Image,
    target_orientation: str = "LPS",
) -> sitk.Image:
    """
    Reorient image to specified anatomical orientation.

    Args:
        image: Input SimpleITK image.
        target_orientation: Target orientation code (e.g., "LPS", "RAS").

    Returns:
        Reoriented image.
    """
    return sitk.DICOMOrient(image, target_orientation)


def read_volume_with_metadata(
    source: Union[str, List[str]],
    series_id: Optional[str] = None,
    orientation: str = "LPS",
) -> sitk.Image:
    """
    Load a medical volume and return the SimpleITK Image object.

    This preserves all metadata and allows access to image properties.

    Args:
        source: Path to DICOM directory, single file, or list of DICOM paths.
        series_id: Optional series UID to select specific series.
        orientation: Target anatomical orientation (default: "LPS").

    Returns:
        SimpleITK Image with proper orientation.

    Example:
        >>> img = read_volume_with_metadata("/path/to/dicom")
        >>> print(img.GetSize())
        >>> print(img.GetSpacing())
    """
    raw_image = _load_image_from_path(source, series_id)
    oriented_image = _reorient_image(raw_image, orientation)
    return oriented_image


def read_volume(
    source: Union[str, List[str]],
    series_id: Optional[str] = None,
    orientation: str = "LPS",
    npz_key: Optional[str] = None,
) -> np.ndarray:
    """
    Load a medical volume from various formats.

    Supports:
        - DICOM directories and files
        - NRRD files (.nrrd)
        - NIfTI files (.nii, .nii.gz)
        - Numpy files (.npy, .npz)

    Args:
        source: Path to file/directory or list of DICOM paths.
        series_id: Optional series UID for DICOM directories.
        orientation: Target anatomical orientation (default: "LPS").
            Only applies to medical imaging formats, not numpy.
        npz_key: For .npz files, the key to load. If None, loads first array.

    Returns:
        3D numpy array with shape (depth, height, width).

    Example:
        >>> volume = read_volume("/path/to/dicom")
        >>> volume = read_volume("scan.nrrd")
        >>> volume = read_volume("data.npy")
    """
    # Handle numpy files separately
    if isinstance(source, str) and _is_numpy_file(source):
        return _load_numpy_array(source, npz_key)
    
    # Medical imaging formats via SimpleITK
    image = read_volume_with_metadata(source, series_id, orientation)
    return sitk.GetArrayFromImage(image).astype(np.int16)
