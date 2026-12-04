import logging
from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import shapely
import xarray as xr
from openeo_processes_dask.process_implementations.exceptions import (
    DimensionLabelCountMismatch,
    DimensionMismatch,
    LabelMismatch,
)

from openeo_processes_dask_ml.process_implementations.utils import dim_utils

logger = logging.getLogger(__name__)

ReplacementValue = float | int | bool

NODATA_ATTRIBUTE_NAME = "nodata"

# Raster coordinates are considered equal if they differ by less than this
# fraction of the pixel spacing.
RASTER_COORDINATE_TOLERANCE_FRACTION_OF_PIXEL = 1e-3


def mask_embeddings(
    data: xr.DataArray,
    mask: xr.DataArray,
    replacement: ReplacementValue | None = None,
) -> xr.DataArray:
    """
    Replace values in an embedding datacube wherever the mask is non-zero / True.

    Spatial dimensions (x/y for raster cubes, geometry for xvec vector cubes) must be
    present in both cubes and must align. If the mask has a temporal dimension, its
    labels must match those of ``data`` exactly. Otherwise, the mask is applied to all
    time steps. Embedding and patch dimensions do not need to be present in the mask.
    A masked spatial location masks the whole chip (all patches, all embedding values).

    :param data: Embedding datacube.
    :param mask: Mask datacube (boolean or numeric). NaN values are treated as "not masked".
    :param replacement: Value to write into masked cells. Defaults to the cube's
        ``nodata`` attribute if present, otherwise NaN.
    :return: Masked datacube with the dimension order, coordinates and attributes of
        ``data``. The replacement value is stored in ``attrs["nodata"]``.
    """
    replacement_value = _resolve_replacement_value(data, replacement)

    spatial_dim_names, is_vector_cube = _get_matching_spatial_dim_names(data, mask)
    temporal_dim_names = _validate_temporal_dims(data, mask)

    mask = _drop_size_one_dims_missing_in_data(data, mask)

    for spatial_dim_name in spatial_dim_names:
        if is_vector_cube:
            mask = _align_vector_mask_dim(data, mask, spatial_dim_name)
        else:
            mask = _align_raster_mask_dim(data, mask, spatial_dim_name)

    _validate_remaining_shared_dims(
        data, mask, already_validated_dims=[*spatial_dim_names, *temporal_dim_names]
    )

    boolean_mask = _to_boolean_mask(mask)

    # All labels have been validated and the mask has been reordered to match `data`.
    # Strip all coordinates so xarray aligns purely by dimension name and size. This
    # avoids exact-alignment failures caused by float tolerance or index types
    # (e.g. xvec's GeometryIndex).
    mask_condition = xr.DataArray(boolean_mask.data, dims=boolean_mask.dims)

    masked_data = data.where(~mask_condition, replacement_value)

    if masked_data.dtype != data.dtype:
        logger.warning(
            f"Masking with replacement value {replacement_value!r} changed the data type "
            f"from {data.dtype} to {masked_data.dtype}."
        )

    masked_data = masked_data.transpose(*data.dims)
    masked_data.attrs = {**data.attrs, NODATA_ATTRIBUTE_NAME: replacement_value}
    return masked_data


# --------------------------------------------------------------------------------------
# Replacement value
# --------------------------------------------------------------------------------------


def _resolve_replacement_value(
    data: xr.DataArray, replacement: ReplacementValue | None
) -> ReplacementValue:
    if replacement is None:
        replacement = data.attrs.get(NODATA_ATTRIBUTE_NAME)
    if replacement is None:
        replacement = np.nan

    is_supported_type = isinstance(replacement, (bool, int, float, np.number, np.bool_))
    if not is_supported_type:
        raise TypeError(
            f"Replacement value must be a number or boolean, got {type(replacement).__name__}."
        )
    return replacement


# --------------------------------------------------------------------------------------
# Spatial dimensions
# --------------------------------------------------------------------------------------


def _get_matching_spatial_dim_names(
    data: xr.DataArray, mask: xr.DataArray
) -> tuple[list[Hashable], bool]:
    """Return the spatial dimension names and whether the cubes are vector cubes."""
    if dim_utils.is_raster_datacube(data) and dim_utils.is_raster_datacube(mask):
        data_spatial_dim_names = list(dim_utils.get_spatial_dim_names(data))
        mask_spatial_dim_names = list(dim_utils.get_spatial_dim_names(mask))
        is_vector_cube = False
    elif dim_utils.is_vector_datacube(data) and dim_utils.is_vector_datacube(mask):
        data_spatial_dim_names = [dim_utils.get_geometry_dim_name(data)]
        mask_spatial_dim_names = [dim_utils.get_geometry_dim_name(mask)]
        is_vector_cube = True
    else:
        raise DimensionMismatch(
            "Data and mask datacubes must both be either raster or vector datacubes."
        )

    if set(data_spatial_dim_names) != set(mask_spatial_dim_names):
        raise DimensionMismatch(
            f"Spatial dimensions of data {data_spatial_dim_names} and mask "
            f"{mask_spatial_dim_names} do not match."
        )
    return data_spatial_dim_names, is_vector_cube


def _align_raster_mask_dim(
    data: xr.DataArray, mask: xr.DataArray, dim_name: Hashable
) -> xr.DataArray:
    """
    Validate that a raster dimension of the mask matches the data (within a tolerance)
    and flip the mask if only the coordinate direction differs.
    """
    _check_label_count(data, mask, dim_name)
    _check_crs_match(_get_raster_crs(data), _get_raster_crs(mask))

    if dim_name not in data.coords or dim_name not in mask.coords:
        return mask

    data_labels = np.asarray(data[dim_name].values)
    mask_labels = np.asarray(mask[dim_name].values)

    if _raster_labels_match(data_labels, mask_labels):
        return mask
    if _raster_labels_match(data_labels, mask_labels[::-1]):
        logger.debug(f"Reversing mask along dimension '{dim_name}' to match data.")
        return mask.isel({dim_name: slice(None, None, -1)})

    raise LabelMismatch(
        f"Labels of spatial dimension '{dim_name}' differ between data and mask."
    )


def _raster_labels_match(data_labels: np.ndarray, mask_labels: np.ndarray) -> bool:
    both_numeric = np.issubdtype(data_labels.dtype, np.number) and np.issubdtype(
        mask_labels.dtype, np.number
    )
    if not both_numeric:
        return bool(np.array_equal(data_labels, mask_labels))

    tolerance = _get_raster_coordinate_tolerance(data_labels)
    return bool(np.allclose(data_labels, mask_labels, rtol=0.0, atol=tolerance))


def _get_raster_coordinate_tolerance(labels: np.ndarray) -> float:
    if labels.size > 1:
        pixel_spacing = float(np.abs(np.median(np.diff(labels))))
        if pixel_spacing > 0:
            return pixel_spacing * RASTER_COORDINATE_TOLERANCE_FRACTION_OF_PIXEL
    return 1e-8 * max(1.0, float(np.abs(labels).max(initial=0.0)))


def _get_raster_crs(cube: xr.DataArray) -> Any | None:
    try:
        return cube.rio.crs
    except Exception:  # rioxarray not available or no CRS information
        return None


def _align_vector_mask_dim(
    data: xr.DataArray, mask: xr.DataArray, dim_name: Hashable
) -> xr.DataArray:
    """
    Validate that the mask contains exactly the same geometries as the data and
    reorder the mask to the geometry order of the data.
    """
    _check_label_count(data, mask, dim_name)
    _check_crs_match(
        _get_geometry_crs(data, dim_name), _get_geometry_crs(mask, dim_name)
    )

    data_geometries_wkb = shapely.to_wkb(np.asarray(data[dim_name].values))
    mask_geometries_wkb = shapely.to_wkb(np.asarray(mask[dim_name].values))

    if np.array_equal(data_geometries_wkb, mask_geometries_wkb):
        return mask

    mask_position_by_geometry = {
        geometry_wkb: position
        for position, geometry_wkb in enumerate(mask_geometries_wkb)
    }
    if len(mask_position_by_geometry) != len(mask_geometries_wkb):
        raise LabelMismatch(
            f"Mask contains duplicate geometries in dimension '{dim_name}', "
            "so it cannot be matched to the data geometries."
        )

    try:
        mask_positions_in_data_order = [
            mask_position_by_geometry[geometry_wkb]
            for geometry_wkb in data_geometries_wkb
        ]
    except KeyError:
        raise LabelMismatch(
            f"Geometries of dimension '{dim_name}' differ between data and mask."
        ) from None

    if len(set(mask_positions_in_data_order)) != len(mask_positions_in_data_order):
        raise LabelMismatch(
            f"Geometries of dimension '{dim_name}' differ between data and mask."
        )

    logger.debug(f"Reordering mask geometries to match data along '{dim_name}'.")
    return mask.isel({dim_name: mask_positions_in_data_order})


def _get_geometry_crs(cube: xr.DataArray, dim_name: Hashable) -> Any | None:
    geometry_index = cube.xindexes.get(dim_name)
    return getattr(geometry_index, "crs", None)


def _check_crs_match(data_crs: Any | None, mask_crs: Any | None) -> None:
    if data_crs is not None and mask_crs is not None and data_crs != mask_crs:
        raise DimensionMismatch(
            f"CRS of data ({data_crs}) and mask ({mask_crs}) do not match."
        )


# --------------------------------------------------------------------------------------
# Temporal dimensions
# --------------------------------------------------------------------------------------


def _validate_temporal_dims(data: xr.DataArray, mask: xr.DataArray) -> list[Hashable]:
    """
    The mask must either have no temporal dimension (it is then applied to all time
    steps) or exactly the same temporal dimensions and labels as the data.
    """
    data_temporal_dim_names = list(data.openeo.temporal_dims or ())
    mask_temporal_dim_names = list(mask.openeo.temporal_dims or ())

    if not mask_temporal_dim_names:
        return []

    if set(mask_temporal_dim_names) != set(data_temporal_dim_names):
        raise LabelMismatch(
            f"Temporal dimensions of mask {mask_temporal_dim_names} do not match those of "
            f"data {data_temporal_dim_names}. The mask must either have no temporal "
            "dimension or exactly the same temporal dimensions as the data."
        )

    for temporal_dim_name in data_temporal_dim_names:
        if not _labels_equal_exactly(data, mask, temporal_dim_name):
            raise LabelMismatch(
                f"Labels of temporal dimension '{temporal_dim_name}' differ between "
                "data and mask."
            )
    return data_temporal_dim_names


# --------------------------------------------------------------------------------------
# Other dimensions
# --------------------------------------------------------------------------------------


def _drop_size_one_dims_missing_in_data(
    data: xr.DataArray, mask: xr.DataArray
) -> xr.DataArray:
    for dim_name in list(mask.dims):
        if dim_name in data.dims:
            continue
        if mask.sizes[dim_name] == 1:
            logger.debug(f"Dropping size-1 dimension '{dim_name}' from mask.")
            mask = mask.isel({dim_name: 0}, drop=True)
        else:
            raise DimensionMismatch(
                f"Mask has dimension '{dim_name}' (size {mask.sizes[dim_name]}) that "
                "does not exist in data."
            )
    return mask


def _validate_remaining_shared_dims(
    data: xr.DataArray,
    mask: xr.DataArray,
    already_validated_dims: Sequence[Hashable],
) -> None:
    """Embedding, patch and any other shared dimensions must match exactly."""
    for dim_name in mask.dims:
        if dim_name in already_validated_dims:
            continue
        _check_label_count(data, mask, dim_name)
        if not _labels_equal_exactly(data, mask, dim_name):
            raise LabelMismatch(
                f"Labels of dimension '{dim_name}' differ between data and mask."
            )


# --------------------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------------------


def _check_label_count(
    data: xr.DataArray, mask: xr.DataArray, dim_name: Hashable
) -> None:
    data_label_count = data.sizes[dim_name]
    mask_label_count = mask.sizes[dim_name]
    if data_label_count != mask_label_count:
        raise DimensionLabelCountMismatch(
            f"Dimension '{dim_name}' has {data_label_count} labels in data but "
            f"{mask_label_count} labels in mask."
        )


def _labels_equal_exactly(
    data: xr.DataArray, mask: xr.DataArray, dim_name: Hashable
) -> bool:
    if data.sizes[dim_name] != mask.sizes[dim_name]:
        return False
    if dim_name in data.coords and dim_name in mask.coords:
        return bool(np.array_equal(data[dim_name].values, mask[dim_name].values))
    return True


def _to_boolean_mask(mask: xr.DataArray) -> xr.DataArray:
    """True where data should be replaced. NaN is treated as 'not masked'."""
    if np.issubdtype(mask.dtype, np.bool_):
        return mask
    if np.issubdtype(mask.dtype, np.number):
        return (mask != 0) & mask.notnull()
    raise TypeError(f"Mask must have a boolean or numeric data type, got {mask.dtype}.")
