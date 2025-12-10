import os
import typing as tp
from dataclasses import dataclass

import cc3d
import cv2
import ipywidgets as ipyw  # type: ignore
import matplotlib.pyplot as plt
import numpy as np
import torch
from IPython.display import display

from .io import read_volume
from .utils import compute_bounding_box, convert_bool_to_on_off


@dataclass
class ViewerParameters:
    projection: tp.Literal["axial", "sagittal", "coronal"] = "sagittal"
    window: tp.Literal["Soft", "Lung", "Brain", "Bone", "Mask"] | None = None
    flip_on: bool = False
    slice_bbox: bool = False
    external_bbox: bool = False
    mask_bbox: bool = False
    component_bbox: bool = False
    contour: bool = False
    keypoints: bool = False
    alpha: float = 0.25
    color_map: bool = False
    clip: tuple[int, int] | None = None
    z: int | None = None
    image_format: tp.Literal["jpeg", "png"] = "jpeg"
    jpeg_quality: int = 99


class PatientViewer:
    """
    A class for displaying 3D medical images with masks and controls.
    Uses fast PNG rendering via ipywidgets.Image for smooth scrolling.
    """

    # Colors for mask overlay (BGR for cv2)
    MASK_COLORS = [
        (0, 0, 255),      # Red
        (0, 255, 0),      # Green
        (255, 0, 0),      # Blue
        (0, 255, 255),    # Yellow
        (255, 0, 255),    # Magenta
        (255, 255, 0),    # Cyan
        (0, 128, 255),    # Orange
        (255, 0, 128),    # Purple
        (128, 255, 0),    # Spring green
        (128, 128, 255),  # Light red
    ]

    def _load_array(
        self,
        data: np.ndarray | torch.Tensor | str,
    ) -> np.ndarray:
        """Load array from file path or convert tensor to numpy."""
        if isinstance(data, str):
            return read_volume(data)
        if isinstance(data, torch.Tensor):
            return data.detach().cpu().numpy()
        return data

    def _build_class_names(
        self,
        mask: np.ndarray | None,
        class_names: list[str] | dict[str, int] | None,
    ) -> list[str]:
        """Build list of class names from mask or provided names."""
        names = ["background"]

        if class_names is not None:
            if isinstance(class_names, dict):
                sorted_names = [k for k, v in sorted(
                    class_names.items(), key=lambda x: x[1])]
                names.extend(str(n) for n in sorted_names if n != "background")
            else:
                names.extend(str(n) for n in class_names if n != "background")
        elif mask is not None:
            for val in np.unique(mask):
                if val != 0:
                    names.append(str(int(val)))

        return names

    def _prepare_mask(
        self,
        mask: np.ndarray | None,
        num_volumes: int,
    ) -> np.ndarray:
        """Prepare mask to match volume dimensions."""
        if mask is None:
            return np.zeros((num_volumes,) + self.volume.shape[1:], dtype=np.uint8)

        if mask.ndim == 3:
            mask = np.stack([mask for _ in range(num_volumes)])
        elif mask.ndim == 4 and mask.shape[0] == 1:
            mask = np.repeat(mask, repeats=num_volumes, axis=0)

        assert mask.shape[0] == num_volumes, "Dimension of images and masks should be equal"
        return mask

    def _compute_component_peaks(self, mask_3d: np.ndarray, offset: int = 0) -> tuple[dict, int]:
        """Compute peak slice indices for each connected component."""
        peaks = {}
        labels, num_components = cc3d.largest_k(
            mask_3d.astype(np.uint8),
            k=30,
            connectivity=26,
            delta=0,
            return_N=True,
        )

        for comp_id in range(1, num_components + 1):
            component_mask = labels == comp_id
            axial = np.argmax(np.sum(component_mask, axis=(1, 2)))
            coronal = np.argmax(np.sum(component_mask, axis=(0, 2)))
            sagittal = np.argmax(np.sum(component_mask, axis=(0, 1)))

            peaks[offset + comp_id] = {
                "axial": axial,
                "coronal": coronal,
                "sagittal": sagittal,
                "flip_axial": component_mask.shape[0] - 1 - axial,
                "flip_coronal": component_mask.shape[1] - 1 - coronal,
                "flip_sagittal": component_mask.shape[2] - 1 - sagittal,
            }

        return peaks, num_components

    def create_names(
        self,
        volume: np.ndarray | torch.Tensor | str,
        mask: np.ndarray | torch.Tensor | str | None,
        class_names: list[str] | dict[str, int] | None = None,
    ) -> None:
        """
        Initialize volume, mask, and compute connected components.

        Args:
            volume: 3D medical image array, tensor, or path to file.
            mask: 3D segmentation mask array, tensor, path, or None.
            class_names: Optional class names as list or dict mapping name->index.
        """
        # Load and prepare volume
        self.volume = self._load_array(volume)
        if self.volume.ndim == 3:
            self.volume = self.volume[None]

        # Load and prepare mask
        mask_arr = self._load_array(mask) if mask is not None else None
        self.class_names = self._build_class_names(mask_arr, class_names)
        self.mask = self._prepare_mask(mask_arr, self.volume.shape[0])

        # Compute mask statistics
        if mask_arr is not None:
            mask_values = self.volume[self.mask > 0]
            if len(mask_values) > 0:
                self.clip_mask = (
                    np.percentile(mask_values, 1),
                    np.percentile(mask_values, 99),
                )
            else:
                self.clip_mask = (float(self.volume.min()),
                                  float(self.volume.max()))
            self.seg_bbox = np.array(
                [compute_bounding_box(m) for m in self.mask])
        else:
            self.clip_mask = (0, 1)
            self.seg_bbox = None

        # Compute connected component peaks
        self.component_peaks = {}
        offset = 0

        if mask_arr is not None:
            if mask_arr.ndim == 4:
                for i in range(self.volume.shape[0]):
                    peaks, count = self._compute_component_peaks(
                        self.mask[i], offset)
                    self.component_peaks.update(peaks)
                    offset += count
            else:
                peaks, count = self._compute_component_peaks(
                    self.mask[0], offset)
                self.component_peaks.update(peaks)
                offset += count

        self.N = offset

    def init_bbox_keypoints(
        self, bbox: tp.Optional[np.ndarray], keypoints: tp.Optional[np.ndarray]
    ) -> None:
        """
        Initialize bounding boxes and keypoints to match the number of images in the volume.

        Args:
        bbox (Optional[np.ndarray]): A bounding box array of shape (N, 4), (1, 4), or (N, M, 4), or None.
        keypoints (Optional[np.ndarray]): A keypoints array of shape (N, K, 2), (1, K, 2), or (K, 2), or None.
        """
        if bbox is None:
            self.bbox = bbox
        elif bbox.ndim == 3 and len(bbox) == 1:
            self.bbox = np.repeat(bbox, repeats=self.volume.shape[0], axis=0)
        elif bbox.ndim == 2:
            self.bbox = np.stack([bbox for _ in range(self.volume.shape[0])])
        else:
            assert (
                len(bbox) == self.volume.shape[0]
            ), f"Num of bboxes {len(bbox)} should be equal to number of images {self.volume.shape[0]}"
            self.bbox = bbox

        if keypoints is None:
            self.keypoints = keypoints
        elif keypoints.ndim == 3 and len(keypoints) == 1:
            self.keypoints = np.repeat(
                keypoints, repeats=self.volume.shape[0], axis=0)
        elif keypoints.ndim == 2:
            self.keypoints = np.stack(
                [keypoints for _ in range(self.volume.shape[0])])
        else:
            assert (
                len(keypoints) == self.volume.shape[0]
            ), f"Num of keypoints {len(keypoints)} should be equal to number of images {self.volume.shape[0]}"
            self.keypoints = keypoints

    def __init__(
        self,
        volume: np.ndarray | str,
        mask: np.ndarray | str | None = None,
        params: ViewerParameters | None = None,
        class_names: dict | None = None,
        bbox: np.ndarray | None = None,
        keypoints: np.ndarray | None = None,
        figsize: tuple[int, int] = (3, 3),
    ) -> None:
        """
        Initializes the widget with the 3D image and mask, sets up initial controls.

        Args:
            volume (np.ndarray): 3D medical image.
            mask (Optional[np.ndarray]): Segmentation mask. Default is None.
            figsize (tuple[int, int]): The size of the figure for display.
        """

        self.create_names(volume, mask, class_names)  # type: ignore
        self.init_bbox_keypoints(bbox, keypoints)

        self.figsize = figsize
        self.cmap = plt.cm.gray  # type: ignore
        self.widget_changed = False

        # Create and display widgets
        if params is None:
            params = ViewerParameters()

        self.image_format = params.image_format
        self.jpeg_quality = params.jpeg_quality

        self.create_widgets(params)

        display(
            ipyw.HBox(
                [
                    self.view_widget,
                    self.clip_widget,
                    self.reverse_bbox,
                    self.colormap_bbox,
                ]
            )
        )
        display(
            ipyw.HBox(
                [
                    self.is_contour,
                    self.external_bbox,
                    self.mask_bbox,
                    self.global_bbox,
                    self.component_bbox,
                    self.is_keypoints,
                ]
            )
        )
        display(ipyw.HBox([self.clip, self.alpha]))
        display(
            ipyw.HBox([self.z, self.component_slicer, self.keypoints_slicer]))

        # Use Image widget for fast rendering (no matplotlib backend needed)
        self.image_widget = ipyw.Image(format=self.image_format)
        display(self.image_widget)

        self.update_view()

    def create_widgets(self, params: ViewerParameters) -> None:
        """
        Creates interactive widgets for controlling the 3D image display.
        """
        button_width = "75px"
        font_size = "10px"

        self.view_widget = ipyw.ToggleButtons(
            options=["axial", "sagittal", "coronal"],
            value=params.projection,
            description="Slice plane selection:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.clip_widget = ipyw.ToggleButtons(
            options=["Soft", "Lung", "Brain", "Bone", "Mask"],
            value=params.window,
            description="Window preset selection:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.reverse_bbox = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.flip_on),
            description="Flip on:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.global_bbox = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.slice_bbox),
            description="Slice bbox:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.external_bbox = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.external_bbox),
            description="External bbox:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.mask_bbox = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.mask_bbox),
            description="Mask bbox:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.component_bbox = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.component_bbox),
            description="Component bbox:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.is_contour = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.contour),
            description="Contour:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.is_keypoints = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.keypoints),
            description="Points:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        self.alpha = ipyw.FloatSlider(
            min=0,
            max=1.0,
            step=0.01,
            continuous_update=True,
            description="Alpha:",
            value=params.alpha,
        )

        self.colormap_bbox = ipyw.ToggleButtons(
            options=["Off", "On"],
            value=convert_bool_to_on_off(params.color_map),
            description="Color map:",
            disabled=False,
            style={
                "description_width": "initial",
                "button_width": button_width,
                "font_size": font_size,
            },
        )

        # Detect if image values are normalized (between -1 and 1)
        vol_min, vol_max = float(
            np.min(self.volume)), float(np.max(self.volume))
        self._is_normalized = vol_min >= -1.0 and vol_max <= 1.0
        self._auto_clip = (vol_min, vol_max)

        if params.window is not None and params.window == "Soft":
            value = (-160, 240) if not self._is_normalized else self._auto_clip
        elif params.window is not None and params.window == "Lung":
            value = (-1000, 0) if not self._is_normalized else self._auto_clip
        elif params.window is not None and params.window == "Brain":
            value = (0, 80) if not self._is_normalized else self._auto_clip
        elif params.window is not None and params.window == "Bone":
            value = (-500, 1300) if not self._is_normalized else self._auto_clip
        elif params.window is not None and params.window == "Mask":
            value = self.clip_mask
        elif params.clip is not None:
            value = params.clip
        elif self._is_normalized:
            # Auto-detect clip range for normalized images
            value = self._auto_clip
        else:
            value = (-160, 240)

        # Use FloatRangeSlider for normalized images, IntRangeSlider otherwise
        if self._is_normalized:
            self.clip = ipyw.FloatRangeSlider(
                value=value,
                min=-10.0,
                max=10.0,
                step=0.01,
                description="Clip:",
                disabled=False,
                continuous_update=False,
                orientation="horizontal",
                readout=True,
                readout_format=".2f",
                layout=ipyw.Layout(width="500px", height="20px"),
            )
        else:
            self.clip = ipyw.IntRangeSlider(
                value=value,
                min=-2000,
                max=2000,
                step=1,
                description="Clip:",
                disabled=False,
                continuous_update=False,
                orientation="horizontal",
                readout=True,
                readout_format="d",
                layout=ipyw.Layout(width="500px", height="20px"),
            )

        self.component_slicer = ipyw.SelectionSlider(
            options=["all"] + [x for x in range(1, self.N + 1)],
            value="all",
            description="Components",
            disabled=False,
            continuous_update=False,
            orientation="horizontal",
            readout=True,
        )

        self.keypoints_slicer = ipyw.SelectionSlider(
            options=["all"]
            + [
                x
                for x in range(
                    0, len(self.keypoints[0]
                           ) if self.keypoints is not None else 0
                )
            ],
            value="all",
            description="Keypoints",
            disabled=False,
            continuous_update=False,
            orientation="horizontal",
            readout=True,
        )

        self._internal_init()

        # Get the correct max slice based on the selected projection
        view = params.projection
        vol_for_view = self.vol[view]
        max_slice = vol_for_view.shape[-1] - 1
        default_slice = params.z if params.z is not None else max_slice // 2

        self.z = ipyw.IntSlider(
            min=0,
            max=max_slice,
            step=1,
            continuous_update=True,
            description="Slice:",
            value=default_slice,
            layout=ipyw.Layout(width="500px", height="20px"),
        )

        # Add observers to handle widget changes
        self.reverse_bbox.observe(self.on_widget_change_flip, names="value")
        self.clip_widget.observe(self.on_widget_change_clip, names="value")
        self.component_slicer.observe(
            self.on_widget_change_comp, names="value")
        self.keypoints_slicer.observe(
            self.on_widget_change_keypoints, names="value")
        self.colormap_bbox.observe(self.on_widget_change, names="value")
        self.view_widget.observe(self.on_widget_change, names="value")
        self.external_bbox.observe(self.on_widget_change, names="value")
        self.mask_bbox.observe(self.on_widget_change, names="value")
        self.global_bbox.observe(self.on_widget_change, names="value")
        self.component_bbox.observe(self.on_widget_change, names="value")
        self.is_contour.observe(self.on_widget_change, names="value")
        self.is_keypoints.observe(self.on_widget_change, names="value")
        self.alpha.observe(self.on_widget_change, names="value")
        self.z.observe(self.on_widget_change, names="value")
        self.clip.observe(self.on_widget_change, names="value")

    def _internal_init(self) -> None:
        """
        Internal initialization of volumes, segmentations, bounding boxes, and keypoints
        in multiple orientations (axial, sagittal, coronal), along with their flipped versions.
        """
        self.max_el = np.max(self.mask)
        orient = {"axial": [1, 2, 0], "sagittal": [
            0, 1, 2], "coronal": [0, 2, 1]}

        # Initialize cache for connected components
        self._cc_cache: dict[tuple[str, int, int], tuple[np.ndarray, int]] = {}
        # Volumes
        self.vol = {
            "axial": np.transpose(self.volume, [0] + [x + 1 for x in orient["axial"]]),
            "sagittal": np.transpose(
                self.volume, [0] + [x + 1 for x in orient["sagittal"]]
            ),
            "coronal": np.transpose(
                self.volume, [0] + [x + 1 for x in orient["coronal"]]
            ),
            "flip_axial": np.transpose(
                self.volume[:, ::-1], [0] + [x + 1 for x in orient["axial"]]
            ),
            "flip_sagittal": np.transpose(
                self.volume[:, ::-1], [0] + [x + 1 for x in orient["sagittal"]]
            ),
            "flip_coronal": np.transpose(
                self.volume[:, ::-1], [0] + [x + 1 for x in orient["coronal"]]
            ),
        }
        # Segmentations
        self.seg: tp.Dict[str, tp.Optional[np.ndarray]] = {}
        if self.mask is not None:
            self.seg = {
                "axial": np.transpose(
                    self.mask, [0] + [x + 1 for x in orient["axial"]]
                ),
                "sagittal": np.transpose(
                    self.mask, [0] + [x + 1 for x in orient["sagittal"]]
                ),
                "coronal": np.transpose(
                    self.mask, [0] + [x + 1 for x in orient["coronal"]]
                ),
                "flip_axial": np.transpose(
                    self.mask[:, ::-1], [0] + [x + 1 for x in orient["axial"]]
                ),
                "flip_sagittal": np.transpose(
                    self.mask[:, ::-1], [0] +
                    [x + 1 for x in orient["sagittal"]]
                ),
                "flip_coronal": np.transpose(
                    self.mask[:, ::-1], [0] +
                    [x + 1 for x in orient["coronal"]]
                ),
            }
        else:
            self.seg = {
                "axial": None,
                "sagittal": None,
                "coronal": None,
                "flip_axial": None,
                "flip_sagittal": None,
                "flip_coronal": None,
            }

        self.ext_bbox: tp.Dict[str, tp.Optional[np.ndarray]] = {}
        if self.bbox is not None:
            self.ext_bbox = {
                "axial": self.bbox[:, orient["axial"]],
                "sagittal": self.bbox[:, orient["sagittal"]],
                "coronal": self.bbox[:, orient["coronal"]],
            }

            flip_bbox = self.bbox.copy()
            flip_bbox[:, 0] = np.array(
                [
                    [
                        self.volume.shape[1] - 1 - bbox[0, 1],
                        self.volume.shape[1] - 1 - bbox[0, 0],
                    ]
                    for bbox in flip_bbox
                ]
            )

            self.ext_bbox["flip_axial"] = flip_bbox[:, orient["axial"]]
            self.ext_bbox["flip_sagittal"] = flip_bbox[:, orient["sagittal"]]
            self.ext_bbox["flip_coronal"] = flip_bbox[:, orient["coronal"]]
        else:
            self.ext_bbox = {
                "axial": None,
                "sagittal": None,
                "coronal": None,
                "flip_axial": None,
                "flip_sagittal": None,
                "flip_coronal": None,
            }

        self.ext_seg_bbox: tp.Dict[str, tp.Optional[np.ndarray]] = {}
        # Bbox by segmentation
        if self.seg_bbox is not None:
            self.ext_seg_bbox = {
                "axial": self.seg_bbox[:, orient["axial"]],
                "sagittal": self.seg_bbox[:, orient["sagittal"]],
                "coronal": self.seg_bbox[:, orient["coronal"]],
            }
            flip_bbox = self.seg_bbox.copy()
            flip_bbox[:, 0] = np.array(
                [
                    [
                        self.volume.shape[1] - 1 - bbox[0, 1],
                        self.volume.shape[1] - 1 - bbox[0, 0],
                    ]
                    for bbox in flip_bbox
                ]
            )
            self.ext_seg_bbox["flip_axial"] = flip_bbox[:, orient["axial"]]
            self.ext_seg_bbox["flip_sagittal"] = flip_bbox[:,
                                                           orient["sagittal"]]
            self.ext_seg_bbox["flip_coronal"] = flip_bbox[:, orient["coronal"]]
        else:
            self.ext_seg_bbox = {
                "axial": None,
                "sagittal": None,
                "coronal": None,
                "flip_axial": None,
                "flip_sagittal": None,
                "flip_coronal": None,
            }

        self.ext_keypoints: tp.Dict[str, tp.Optional[np.ndarray]] = {}
        if self.keypoints is not None:
            self.ext_keypoints = {
                "axial": self.keypoints[:, :, orient["axial"]],
                "sagittal": self.keypoints[:, :, orient["sagittal"]],
                "coronal": self.keypoints[:, :, orient["coronal"]],
            }

            flip_keypoints = self.keypoints.copy()
            flip_keypoints[:, :, 0] = np.array(
                [
                    self.volume.shape[1] - 1 - flip_keypoints[:, :, 0],
                ]
            )
            self.ext_keypoints["flip_axial"] = flip_keypoints[:,
                                                              :, orient["axial"]]
            self.ext_keypoints["flip_sagittal"] = flip_keypoints[
                :, :, orient["sagittal"]
            ]
            self.ext_keypoints["flip_coronal"] = flip_keypoints[:,
                                                                :, orient["coronal"]]
        else:
            self.ext_keypoints = {
                "axial": None,
                "sagittal": None,
                "coronal": None,
                "flip_axial": None,
                "flip_sagittal": None,
                "flip_coronal": None,
            }

        # Change basic figsize
        if self.figsize == (7, 7) and self.volume.shape[0] != 1:
            self.figsize = (7 * self.volume.shape[0], 7)

    def on_widget_change_clip(self, change: dict) -> None:
        """
        Updates the view based on the clip selection.

        Args:
            change (dict): The change information from the widget.
        """
        if self._is_normalized:
            # For normalized images, use auto-detected range for all presets
            self.clip.value = self._auto_clip
        elif self.clip_widget.value == "Soft":
            self.clip.value = (-160, 240)
        elif self.clip_widget.value == "Lung":
            self.clip.value = (-1000, 0)
        elif self.clip_widget.value == "Brain":
            self.clip.value = (-40, 80)
        elif self.clip_widget.value == "Bone":
            self.clip.value = (-500, 1300)
        elif self.clip_widget.value == "Mask":
            self.clip.value = self.clip_mask

        self.update_view()

    def _get_cached_components(
        self, view: str, img_idx: int, z: int
    ) -> tuple[np.ndarray, int]:
        """
        Get connected components for a 2D slice, using cache to avoid recomputation.

        Args:
            view: The current view orientation (e.g., 'axial', 'flip_sagittal')
            img_idx: Index of the image in the batch
            z: Slice index

        Returns:
            Tuple of (labeled array, number of components)
        """
        cache_key = (view, img_idx, z)
        if cache_key not in self._cc_cache:
            seg = self.seg[view]
            if seg is not None:
                mask_2d = seg[img_idx, :, :, z].astype(np.uint8)
                labels_out, N = cc3d.largest_k(
                    mask_2d, k=30, connectivity=8, delta=0, return_N=True
                )
                self._cc_cache[cache_key] = (labels_out, N)
            else:
                self._cc_cache[cache_key] = (np.array([]), 0)
        return self._cc_cache[cache_key]

    def on_widget_change_flip(self, change: dict) -> None:
        """
        Updates the view when a widget is changed.

        Args:
            change (dict): The change information from the widget.
        """
        self.update_view()

    def on_widget_change(self, change: dict) -> None:
        """
        Updates the view when a widget is changed.

        Args:
            change (dict): The change information from the widget.
        """
        self.update_view()

    def on_widget_change_comp(self, change: dict) -> None:
        """
        Updates the view based on the component selection.

        Args:
            change (dict): The change information from the component slicer widget.
        """
        if self.component_slicer.value != "all":
            # self.z.value = np.argmax(
            #    np.sum((self.labels_out == self.component_slicer.value), axis=(0, 1))
            # )
            view = self.view_widget.value
            flip = self.reverse_bbox.value == "On"
            if flip:
                view = f"flip_{view}"
            self.z.value = self.component_peaks[self.component_slicer.value][view]

        self.update_view()

    def on_widget_change_keypoints(self, change: dict) -> None:
        """
        Updates the view based on the keypoint selection.

        Args:
            change (dict): The change information from the component slicer widget.
        """

        if self.keypoints_slicer.value != "all":
            view = self.view_widget.value
            flip = self.reverse_bbox.value == "On"
            if flip:
                view = f"flip_{view}"
            ext_kp = self.ext_keypoints[view]
            if ext_kp is not None:
                self.z.value = ext_kp[0, self.keypoints_slicer.value, -1]

        self.update_view()

    def _render_image(self, image_2d: np.ndarray, clip_min: float, clip_max: float) -> np.ndarray:
        """Render a 2D image slice to uint8 BGR format."""
        img_normalized = np.clip(
            (image_2d - clip_min) / (clip_max - clip_min + 1e-8), 0, 1)
        img_uint8 = (img_normalized * 255).astype(np.uint8)
        return cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)

    def _overlay_mask(self, rgb: np.ndarray, mask_2d: np.ndarray, alpha: float) -> np.ndarray:
        """Overlay colored mask on the image."""
        unique_labels = np.unique(mask_2d)
        for label in unique_labels:
            if label == 0:
                continue
            color = self.MASK_COLORS[(int(label) - 1) % len(self.MASK_COLORS)]
            mask_region = mask_2d == label
            for c in range(3):
                rgb[:, :, c] = np.where(
                    mask_region,
                    ((1 - alpha) * rgb[:, :, c] +
                     alpha * color[c]).astype(np.uint8),
                    rgb[:, :, c]
                )
        return rgb

    def _draw_rectangle(self, img: np.ndarray, mask: np.ndarray, color: tuple, thickness: int = 1) -> np.ndarray:
        """Draw bounding box rectangle on image."""
        pos = np.where(mask)
        if len(pos[0]) > 0:
            y_min, y_max = int(np.min(pos[0])), int(np.max(pos[0]))
            x_min, x_max = int(np.min(pos[1])), int(np.max(pos[1]))
            cv2.rectangle(img, (x_min, y_min),
                          (x_max, y_max), color, thickness, cv2.LINE_AA)
        return img

    def _draw_contours(
        self,
        img: np.ndarray,
        mask_2d: np.ndarray,
        color: tuple = (0, 0, 255),
        thickness: int = 1
    ) -> np.ndarray:
        """Draw contours on image."""
        contours, _ = cv2.findContours(
            mask_2d, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, contours, -1, color, thickness, cv2.LINE_AA)
        return img

    def update_view(self) -> None:
        """
        Updates and displays the current 2D slice using fast PNG rendering.
        If volume is 3D, one image is drawn; if 4D (N, D, H, W), N images are concatenated.
        """
        # Get widget values
        clip_min, clip_max = self.clip.value
        global_bbox = self.global_bbox.value == "On"
        component_bbox = self.component_bbox.value == "On"
        external_bbox = self.external_bbox.value == "On"
        mask_bbox = self.mask_bbox.value == "On"
        colormap = self.colormap_bbox.value == "On"
        is_contour = self.is_contour.value == "On"
        is_keypoints = self.is_keypoints.value == "On"
        alpha = self.alpha.value
        view = self.view_widget.value
        flip = self.reverse_bbox.value == "On"

        # Choose the orientation
        if flip:
            view = f"flip_{view}"
        vol = self.vol[view]
        seg = self.seg[view]
        ext_bbox = self.ext_bbox[view]
        ext_seg_bbox = self.ext_seg_bbox[view]
        ext_keypoints = self.ext_keypoints[view]
        self.z.max = vol.shape[-1] - 1
        z = max(0, min(self.z.value, vol.shape[-1] - 1))

        n_imgs = vol.shape[0]
        rendered_images = []

        for i in range(n_imgs):
            image_2d = vol[i, :, :, z]
            rgb = self._render_image(image_2d, clip_min, clip_max)

            if seg is not None:
                mask_2d = seg[i, :, :, z].astype(np.uint8)
                rgb = self._overlay_mask(rgb, mask_2d, alpha)

                if global_bbox:
                    rgb = self._draw_rectangle(
                        rgb, mask_2d, (0, 255, 0))  # Green

                if is_contour:
                    rgb = self._draw_contours(rgb, mask_2d, (0, 0, 255))  # Red

                if component_bbox:
                    labels_out, N = self._get_cached_components(view, i, z)
                    for j_comp in range(N):
                        rgb = self._draw_rectangle(rgb, (labels_out == (
                            j_comp + 1)).astype(np.uint8), (255, 0, 0))  # Blue

            if is_keypoints and (ext_keypoints is not None):
                for kp in ext_keypoints[i]:
                    kz, ky, kx = kp
                    if int(kx) == z:
                        cv2.drawMarker(
                            # Cyan
                            rgb, (int(ky), int(kz)), (255, 255, 0), cv2.MARKER_CROSS, 10, 2)

            if external_bbox and (ext_bbox is not None):
                zmin, zmax = ext_bbox[i][2]
                if zmin <= z <= zmax:
                    (ymin, ymax), (xmin, xmax) = ext_bbox[i][0], ext_bbox[i][1]
                    cv2.rectangle(rgb, (int(xmin), int(ymin)), (int(
                        # Yellow
                        xmax), int(ymax)), (0, 255, 255), 1, cv2.LINE_AA)

            if mask_bbox and (ext_seg_bbox is not None):
                zmin, zmax = ext_seg_bbox[i][2]
                if zmin <= z <= zmax:
                    (ymin, ymax), (xmin,
                                   xmax) = ext_seg_bbox[i][0], ext_seg_bbox[i][1]
                    cv2.rectangle(rgb, (int(xmin), int(ymin)),
                                  # Red
                                  (int(xmax), int(ymax)), (0, 0, 255), 1, cv2.LINE_AA)

            rendered_images.append(rgb)

        # Concatenate images horizontally if multiple
        if len(rendered_images) > 1:
            # Ensure same height for concatenation
            max_h = max(img.shape[0] for img in rendered_images)
            separator_width = 10  # pixels for white vertical line
            padded = []
            for idx, img in enumerate(rendered_images):
                if img.shape[0] < max_h:
                    pad = np.zeros(
                        (max_h - img.shape[0], img.shape[1], 3), dtype=np.uint8)
                    img = np.vstack([img, pad])
                padded.append(img)
                # Add white vertical line separator between images (not after the last one)
                if idx < len(rendered_images) - 1:
                    separator = np.full(
                        (max_h, separator_width, 3), 255, dtype=np.uint8)
                    padded.append(separator)
            final_image = np.hstack(padded)
        else:
            final_image = rendered_images[0]

        # Add colormap legend if enabled
        if colormap and seg is not None:
            separator_width = 10  # pixels for white vertical line
            legend_width = 150
            # Create white separator line
            separator = np.full(
                (final_image.shape[0], separator_width, 3), 255, dtype=np.uint8)
            legend = np.zeros(
                (final_image.shape[0], legend_width, 3), dtype=np.uint8)
            n_classes = len(self.class_names)
            step = final_image.shape[0] // max(n_classes, 1)
            for idx, name in enumerate(self.class_names):
                y_pos = idx * step + step // 2
                if idx > 0:
                    color = self.MASK_COLORS[(idx - 1) % len(self.MASK_COLORS)]
                    cv2.rectangle(legend, (5, y_pos - 8),
                                  (25, y_pos + 8), color, -1)
                cv2.putText(legend, name[:15], (30, y_pos + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            final_image = np.hstack([final_image, separator, legend])

        # Resize based on figsize (approximate: 100 pixels per inch)
        target_width = int(self.figsize[0] * 100)
        h, w = final_image.shape[:2]
        scale = target_width / w
        new_size = (target_width, int(h * scale))
        final_image = cv2.resize(
            final_image, new_size, interpolation=cv2.INTER_LINEAR)

        # Encode image based on selected format
        if self.image_format == 'jpeg':
            _, img_data = cv2.imencode(
                '.jpg', final_image, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        else:
            _, img_data = cv2.imencode('.png', final_image)
        self.image_widget.value = img_data.tobytes()
