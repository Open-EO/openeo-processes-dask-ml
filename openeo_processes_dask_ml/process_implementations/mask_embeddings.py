import logging

import numpy as np
import xarray as xr
from openeo_processes_dask.process_implementations.exceptions import (
    DimensionLabelCountMismatch,
    DimensionMismatch,
    LabelMismatch,
)
from openeo_processes_dask.process_implementations.logic import _not

from openeo_processes_dask_ml.process_implementations.utils import dim_utils

logger = logging.getLogger(__name__)


def mask_embeddings(data: xr.DataArray, mask: xr.DataArray, replacement=None):
    if replacement is None:
        replacement = np.nan

    if dim_utils.is_raster_datacube(data) and dim_utils.is_raster_datacube(mask):
        data_spatial_dims = dim_utils.get_spatial_dim_names(data)
        mask_spatial_dims = dim_utils.get_spatial_dim_names(mask)

    elif dim_utils.is_vector_datacube(data) and dim_utils.is_vector_datacube(mask):
        data_spatial_dims = [dim_utils.get_geometry_dim_name(data)]
        mask_spatial_dims = [dim_utils.get_geometry_dim_name(data)]

    else:
        raise DimensionMismatch(
            "Data and Mask datacubes must both be either raster or vector cubes."
        )

    data = data.squeeze()
    mask = mask.squeeze()

    data_temporal_dims = data.openeo.temporal_dims
    mask_temporal_dims = mask.openeo.temporal_dims

    check_temporal_labels = True
    if not set(data_temporal_dims) == set(mask_temporal_dims):
        check_temporal_labels = False
        # To continue with a valid case, mask shouldn't have a temporal dimension, so that the mask will be applied to all the temporal labels
        if len(mask_temporal_dims) != 0:
            raise DimensionMismatch(
                f"data and mask temporal dimensions do no match: data has temporal dimensions ({data_temporal_dims}) and mask {mask_temporal_dims}."
            )
    if check_temporal_labels:
        # Check if temporal labels correspond
        for n in data_temporal_dims:
            data_temporal_labels = data[n].values
            mask_temporal_labels = mask[n].values
            data_n_labels = len(data_temporal_labels)
            mask_n_labels = len(mask_temporal_labels)

            if not data_n_labels == mask_n_labels:
                raise DimensionLabelCountMismatch(
                    f"data and mask temporal dimensions do no match: data has {data_n_labels} temporal dimensions labels and mask {mask_n_labels}."
                )
            elif not all(data_temporal_labels == mask_temporal_labels):
                raise LabelMismatch(
                    f"data and mask temporal dimension labels don't match for dimension {n}."
                )

    # From the process definition: https://processes.openeo.org/#mask
    # The data cubes have to be compatible except that the horizontal spatial dimensions (axes x and y) will be aligned implicitly by resample_cube_spatial.
    apply_resample_cube_spatial = False

    # Check if spatial dimensions have the same name
    if not set(data_spatial_dims) == set(mask_spatial_dims):
        raise DimensionMismatch(
            f"data and mask spatial dimensions do no match: data has spatial dimensions ({data_spatial_dims}) and mask {mask_spatial_dims}"
        )

    # Check if spatial labels correspond
    for n in data_spatial_dims:
        data_spatial_labels = data[n].values
        mask_spatial_labels = mask[n].values
        data_n_labels = len(data_spatial_labels)
        mask_n_labels = len(mask_spatial_labels)

        if not data_n_labels == mask_n_labels:
            apply_resample_cube_spatial = True
            logger.info(
                f"data and mask spatial dimension labels don't match: data has ({data_n_labels}) labels and mask has {mask_n_labels} for dimension {n}."
            )
        elif not all(data_spatial_labels == mask_spatial_labels):
            apply_resample_cube_spatial = True
            logger.info(
                f"data and mask spatial dimension labels don't match for dimension {n}, i.e. the coordinate values are different."
            )

    if apply_resample_cube_spatial:
        # difference between vector and raster cube.
        raise NotImplementedError("Resampling of cubes not implemented.")

    original_dim_order = data.dims
    requied_dim_order = (
        *dim_utils.get_embedding_dim_names(data),
        data_temporal_dims[0] if len(data_temporal_dims) > 0 else (),
        *data_spatial_dims,
    )

    data = data.transpose(*requied_dim_order, missing_dims="ignore")
    mask = mask.transpose(*requied_dim_order, missing_dims="ignore")

    data = data.where(_not(mask), replacement)

    data = data.transpose(*original_dim_order)

    return data
