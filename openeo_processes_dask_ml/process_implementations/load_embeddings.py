import hashlib
import json
import logging
import math
import os
import re
import shutil
import tempfile
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime as Datetime
from pathlib import Path
from urllib.parse import urlparse

import dask
import fsspec
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyproj
import pystac
import pystac_client
import rioxarray  # dont remove (even if your IDE says it is unused)
import shapely
import xarray as xr
import xvec  # dont remove (even if your IDE says it is unused)
from dask import array as da
from fsspec.core import url_to_fs
from numpy.typing import NDArray
from openeo_pg_parser_networkx.pg_schema import BoundingBox, TemporalInterval
from openeo_processes_dask.process_implementations.cubes._filter import _reproject_bbox
from openeo_processes_dask.process_implementations.exceptions import (
    DimensionMissing,
    OpenEOException,
)

from openeo_processes_dask_ml.process_implementations import constants
from openeo_processes_dask_ml.process_implementations.utils import (
    dim_utils,
    download_utils,
    stac_utils,
    zarr_utils,
    zip_utils,
)
from openeo_processes_dask_ml.process_implementations.utils.geometry_spatial_hash import (
    GeometrySpatialHash,
)

logger = logging.getLogger(__name__)


def _get_item_time(stac_item: pystac.Item) -> Datetime:
    """
    Extracts the time from a STAC item. Returns datetime property if present,
    and start_datetime if datetime is not present
    :param stac_item: The pystac.Item object
    :return: datetime object
    """
    if isinstance(stac_item.datetime, Datetime):
        return stac_item.datetime

    dt_start = stac_item.properties.get("start_datetime")
    if isinstance(dt_start, str):
        start = Datetime.fromisoformat(dt_start)
        return start

    # in theory this should never occur as it would violate the STAC spec
    raise ValueError("Could not determine the item's datetime")


def _match_geom_in_list(
    geometry_list: list[shapely.geometry.base.BaseGeometry],
    geometry: shapely.geometry.base.BaseGeometry,
    tolerance: float,
) -> int | None:
    """
    Check weather a geometry is already present in a list of geometries, considering a
    coordinate matching tolerance to accomate for float rounding errors
    :param geometry_list: List of NORMALIZED geometries to check
    :param geometry: the NORMALIZED geometry to check
    :param tolerance: Tolerance to check
    :return: index of polygon in list, None if polygon is not present in list
    """
    for i, p in enumerate(geometry_list):
        if p.equals_exact(geometry, tolerance=tolerance):
            return i
    return None


def _monotonic_bounds_slice(coord_values, lo, hi):
    """
    Return a contiguous slice selecting coords within [lo, hi],
    working for both ascending and descending coordinates.
    """
    coord_values = np.asarray(coord_values)

    # normalize the requested range
    if lo > hi:
        lo, hi = hi, lo

    mask = (coord_values >= lo) & (coord_values <= hi)
    idx = np.flatnonzero(mask)

    if idx.size == 0:
        return None  # no overlap

    # idx is contiguous for monotonic coords (either direction)
    return slice(int(idx[0]), int(idx[-1]) + 1)


def _snap_slice_to_chunks(
    slc: slice | None,
    dim_size: int,
    chunks: int | Sequence[int] | None,
) -> slice | None:
    """Expand a slice outwards so that it covers only *whole* chunks.

    Parameters
    ----------
    slc
        The slice to expand (``step`` must be ``None`` or ``1``).
    dim_size
        Length of the dimension the slice refers to.
    chunks
        Either a single chunk length (uniform chunking, as reported by
        ``encoding["preferred_chunks"]``) or a sequence of per-chunk lengths
        (as reported by ``DataArray.chunksizes``).

    Returns
    -------
    slice
        A slice whose ``start`` sits on a chunk boundary and whose ``stop``
        sits on a chunk boundary (or at ``dim_size``), and which always
        contains the original slice.
    """
    if slc is None or not chunks:
        return slc

    start, stop, step = slc.indices(dim_size)  # normalises None / negatives
    if step != 1:
        raise ValueError("Chunk snapping is only supported for contiguous slices.")
    if start >= stop:  # empty selection -> nothing to snap
        return slice(start, stop)

    if isinstance(chunks, (int, np.integer)):
        # ---- uniform chunking ------------------------------------------
        chunk = int(chunks)
        if chunk <= 0:
            return slice(start, stop)
        new_start = (start // chunk) * chunk
        new_stop = min(((stop + chunk - 1) // chunk) * chunk, dim_size)
    else:
        # ---- irregular chunking (e.g. dask chunksizes) -------------------
        bounds = np.concatenate(([0], np.cumsum(np.asarray(chunks, dtype=np.int64))))
        # largest boundary <= start
        i = int(np.searchsorted(bounds, start, side="right")) - 1
        # smallest boundary >= stop
        j = int(np.searchsorted(bounds, stop, side="left"))
        new_start = int(bounds[max(i, 0)])
        new_stop = int(min(bounds[min(j, len(bounds) - 1)], dim_size))

    return slice(new_start, new_stop)


def _load_zarr(
    path: str, bbox: BoundingBox | None, temporal_extent: TemporalInterval | None
) -> xr.DataArray:
    cache_dir = Path(constants.DATA_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)

    if zip_utils.is_zip(path):
        store_path = _get_extracted_store(path, cache_dir)
    else:
        store_path = path

    ds = zarr_utils.open_zarr_auto(store_path)

    # inspect for CRS:
    crs = ds.rio.crs
    if crs is None:
        x_dim, y_dim = dim_utils.get_spatial_dim_names(ds)
        x_coords = ds.coords[x_dim].values
        y_coords = ds.coords[y_dim].values

        x_is_between = np.all((x_coords >= -181) & (x_coords <= 181))
        y_is_between = np.all((y_coords >= -91) & (y_coords <= 91))

        if x_is_between and y_is_between:
            logger.warning(
                "Could not detect a CRS in the zarr store. Assuming EPSG:4326"
            )
            crs = pyproj.CRS.from_epsg(4326)
        else:
            raise OpenEOException("Could not determine CRS of data in zarr store.")

    data_vars = list(ds.data_vars)
    if len(data_vars) == 1:
        var_name = data_vars[0]
    elif "embeddings" in ds.data_vars:
        var_name = "embeddings"
    elif "embedding" in ds.data_vars:
        var_name = "embedding"
    else:
        raise KeyError(
            f"Store has multiple variables {data_vars}, and no 'embedding' or "
            f"'embeddings' variable."
        )

    embedding_datacube = ds[var_name]
    preferred_chunks = embedding_datacube.encoding.get("preferred_chunks")

    try:
        band_dim = dim_utils.get_band_dim_name(embedding_datacube)
        embedding_datacube = embedding_datacube.rename({band_dim: "embedding"})
        if preferred_chunks and band_dim in preferred_chunks:
            preferred_chunks = dict(preferred_chunks)
            preferred_chunks["embedding"] = preferred_chunks.pop(band_dim)
    except DimensionMissing:
        pass

    try:
        time_dim = dim_utils.get_time_dim_name(embedding_datacube)
    except DimensionMissing:
        time_dim = None
    if time_dim is not None:
        time_coords = embedding_datacube.coords[time_dim].values
        time_dim_dtype = embedding_datacube.coords[time_dim].dtype

        if not np.issubdtype(time_dim_dtype, np.datetime64):
            if np.issubdtype(time_dim_dtype, np.integer) and max(time_coords) < 3000:
                new_time_coords = pd.to_datetime(time_coords, format="%Y")
            elif np.issubdtype(time_dim_dtype, np.integer) and max(time_coords) >= 3000:
                new_time_coords = pd.to_datetime(time_coords, unit="s")
            else:
                raise NotImplementedError(
                    f"No time decoding implemented for temporal dimension of"
                    f" dtype {time_dim_dtype}"
                )
            embedding_datacube = embedding_datacube.assign_coords(
                {time_dim: new_time_coords}
            )

    if bbox is not None:
        bbox_reproj = _reproject_bbox(bbox, target_crs=crs.to_string())
        x_start, x_end = bbox_reproj.west, bbox_reproj.east
        y_start, y_end = bbox_reproj.south, bbox_reproj.north

        x_coord_name, y_coord_name = dim_utils.get_spatial_dim_names(embedding_datacube)
        x_coord_values = embedding_datacube.coords[x_coord_name].values
        y_coord_values = embedding_datacube.coords[y_coord_name].values

        x_slice = _monotonic_bounds_slice(x_coord_values, x_start, x_end)
        y_slice = _monotonic_bounds_slice(y_coord_values, y_start, y_end)

        if x_slice is None or y_slice is None:
            raise ValueError("Bounding box does not intersect the datacube")

        if preferred_chunks:
            x_dim = embedding_datacube[x_coord_name].dims[0]
            y_dim = embedding_datacube[y_coord_name].dims[0]

            x_slice = _snap_slice_to_chunks(
                x_slice,
                embedding_datacube.sizes[x_dim],
                preferred_chunks.get(x_dim),
            )
            y_slice = _snap_slice_to_chunks(
                y_slice,
                embedding_datacube.sizes[y_dim],
                preferred_chunks.get(y_dim),
            )

        embedding_datacube = embedding_datacube.isel(
            {x_coord_name: x_slice, y_coord_name: y_slice}
        )

    if temporal_extent is not None and time_dim is not None:
        t_start = temporal_extent.start.to_numpy()
        t_end = temporal_extent.end.to_numpy()
        time_vals = np.asarray(embedding_datacube.coords[time_dim].values)
        mask = (time_vals >= t_start) & (time_vals <= t_end)
        idx = np.flatnonzero(mask)
        embedding_datacube = embedding_datacube.isel({time_dim: idx})

    if preferred_chunks:
        embedding_datacube = embedding_datacube.chunk(preferred_chunks)
        # drop shard encoding to not cause problems further down the line
        embedding_datacube.encoding.pop("shards", None)
    else:
        embedding_datacube = embedding_datacube.chunk()

    return embedding_datacube.rio.write_crs(crs)


def _get_extracted_store(path: str, cache_dir: Path) -> Path:
    """
    Ensure the zip referenced by `path` is extracted in the cache dir and
    return the path to the extracted zarr store. Uses `path` as the ID so
    work is not repeated.
    """
    path_id = hashlib.sha256(path.encode("utf-8")).hexdigest()[:16]
    zip_stem = Path(urlparse(path).path).stem
    extract_dir = cache_dir / f"{zip_stem}_{path_id}"

    # Fast path: already extracted and non-empty.
    if extract_dir.exists() and any(extract_dir.iterdir()):
        return _find_store(extract_dir)

    tmp_root = Path(tempfile.mkdtemp(prefix=f".tmp_{path_id}_", dir=cache_dir))
    staging_dir = tmp_root / "extracted"
    staging_dir.mkdir()

    try:
        if _is_local_path(path):
            local_zip = Path(path)
            if not local_zip.is_file():
                raise FileNotFoundError(f"Local zip not found: {path}")
            zip_utils.extract_zip_archive(local_zip, staging_dir)
        else:
            downloaded_zip = tmp_root / f"{path_id}.zip"
            download_utils.download(path, target_path=downloaded_zip)
            zip_utils.extract_zip_archive(downloaded_zip, staging_dir)
            downloaded_zip.unlink()

        # Remove an empty leftover directory if one exists from an earlier crash.
        if extract_dir.exists() and not any(extract_dir.iterdir()):
            try:
                extract_dir.rmdir()
            except OSError:
                pass

        try:
            os.replace(staging_dir, extract_dir)
        except OSError:
            # Another concurrent worker populated `extract_dir` first.
            if not (extract_dir.exists() and any(extract_dir.iterdir())):
                raise
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    return _find_store(extract_dir)


def _is_local_path(path: str) -> bool:
    """Return True if `path` refers to a file on the local machine."""
    parsed = urlparse(path)
    # No scheme, or a file:// scheme, or a Windows drive letter -> local.
    if parsed.scheme in ("", "file"):
        return True
    if len(parsed.scheme) == 1:  # e.g. "C:\..." parsed as scheme "c"
        return True
    return False


def _find_store(extract_dir: Path) -> Path:
    """
    Locate the zarr store inside `extract_dir`. Handles the common case
    where a zip contains a single top-level folder (the store itself).
    """
    # A .zarr directory anywhere near the top is the store.
    zarr_dirs = list(extract_dir.glob("*.zarr")) + list(extract_dir.glob("*/*.zarr"))
    if zarr_dirs:
        return zarr_dirs[0]

    # Otherwise, if there's a single top-level entry, assume it's the store.
    entries = [p for p in extract_dir.iterdir() if not p.name.startswith("__")]
    if len(entries) == 1 and entries[0].is_dir():
        return entries[0]

    # Fall back to the extraction dir itself.
    return extract_dir


def _load_tiff(path: str) -> xr.DataArray:
    dc = rioxarray.open_rasterio(path, chunks=True)
    dc = dc.rename({"band": "embedding"})  # rename bands dim to embedding

    # squeeze x and y if its only 1 (i.e. tiff only has one pixel
    if len(dc.coords["x"]) == 1 and len(dc.coords["y"]) == 1:
        dc = dc.squeeze(dim=["x", "y"], drop=True)
    else:
        # we assume that we have (re-alligned) ViT patch embeddings
        # as vit patch embeddings do not contain content about their (spatial) location
        # we drop the x and y coords
        dc = dc.drop_vars(["x", "y"])
        dc = dc.rename({"x": "patch_x", "y": "patch_y"})
    # todo: what if tiff contains embeddins that are NOT ViT patch embeddings?

    dc.attrs.clear()  # remove rioxarray stats
    return dc


def _fixed_size_list_to_numpy(
    col: pa.ChunkedArray | pa.Array,
    emb_col_shape: tuple[int, ...],
    actual_emb_shape: tuple[int, ...],
    dtype,
) -> np.ndarray:
    """(Nested) FixedSizeList column -> ndarray of shape (n_rows, *emb_shape), near zero-copy.

    The resulting embedding shape is determined as follows:

    * If ``actual_emb_shape`` is None or equals ``emb_col_shape``, the (nested)
      FixedSizeLists are unwrapped and the result has shape ``(n_rows, *emb_col_shape)``.
    * If the column is a flat FixedSizeList (``len(emb_col_shape) == 1``) whose size
      equals ``math.prod(actual_emb_shape)``, each embedding is reshaped to
      ``actual_emb_shape`` and the result has shape ``(n_rows, *actual_emb_shape)``.
    * Otherwise a ValueError is raised.
    """
    emb_col_shape = tuple(emb_col_shape)
    actual_emb_shape = tuple(actual_emb_shape)

    # Determine the target per-row shape before doing any work.
    if actual_emb_shape == emb_col_shape:
        target_shape = emb_col_shape
    elif len(emb_col_shape) == 1 and emb_col_shape[0] == math.prod(actual_emb_shape):
        target_shape = actual_emb_shape
    else:
        raise ValueError(
            f"Mismatch between embedding shape in metadata ({actual_emb_shape}) and "
            f"embedding vectors in parquet file ({emb_col_shape}). shapes must be equal,"
            f" or the column must be a flat FixedSizeList whose size equals the product "
            f"of the requested shape."
        )

    arr = col.combine_chunks() if isinstance(col, pa.ChunkedArray) else col
    n_rows = len(arr)
    for _ in emb_col_shape:  # peel off one FixedSizeList level per embedding dimension
        if arr.null_count:
            # flatten() silently drops null lists -> reshape would fail cryptically
            raise ValueError("Null embeddings are not supported.")
        arr = arr.flatten()  # respects slice offsets

    # The flattened values are contiguous and row-major, so reshaping to either
    # (n_rows, *emb_col_shape) or (n_rows, *actual_emb_shape) is a view, not a copy.
    return (
        arr.to_numpy(zero_copy_only=False)
        .reshape(n_rows, *target_shape)
        .astype(dtype, copy=False)
    )


def _geoparquet_file_crs(col_meta: dict) -> pyproj.CRS:
    """CRS of a GeoParquet geometry column according to the GeoParquet spec."""
    if "crs" not in col_meta:  # absent -> OGC:CRS84 by spec
        return pyproj.CRS.from_user_input("OGC:CRS84")
    crs = col_meta["crs"]
    if crs is None:  # explicit null -> undefined CRS
        raise ValueError("GeoParquet geometry column has an undefined CRS.")
    if isinstance(crs, dict):  # PROJJSON
        return pyproj.CRS.from_json_dict(crs)
    return pyproj.CRS.from_user_input(crs)


def _bbox_polygon_in_crs(
    bbox: BoundingBox, target_crs: pyproj.CRS, densify: bool = True
) -> shapely.Polygon:
    """
    Reproject the bbox *polygon* into target_crs.
    The result is the true (possibly rotated/curved) footprint, not its envelope.
    """
    src_crs = pyproj.CRS.from_user_input(bbox.crs if bbox.crs is not None else 4326)
    poly = shapely.box(bbox.west, bbox.south, bbox.east, bbox.north)

    if src_crs.equals(target_crs, ignore_axis_order=True):
        return poly

    if densify:
        # add vertices along the edges so curvature in the target CRS is captured
        max_seg = max(bbox.east - bbox.west, bbox.north - bbox.south) / 20
        if max_seg > 0:
            poly = shapely.segmentize(poly, max_seg)

    transformer = pyproj.Transformer.from_crs(src_crs, target_crs, always_xy=True)
    return shapely.transform(poly, transformer.transform, interleaved=False)


def _covering_bbox_filter(
    col_meta: dict, xmin: float, ymin: float, xmax: float, ymax: float
) -> pc.Expression | None:
    """
    Build a pyarrow filter on the GeoParquet 1.1 bbox covering column, if present.
    This lets pyarrow skip entire row groups via column statistics.
    """
    covering = col_meta.get("covering", {}).get("bbox")
    if not covering:
        return None

    def field(key: str) -> pc.Expression:
        return pc.field(*covering[key])  # e.g. ["bbox", "xmin"] -> nested field ref

    return (
        (field("xmin") <= xmax)
        & (field("xmax") >= xmin)
        & (field("ymin") <= ymax)
        & (field("ymax") >= ymin)
    )


@dask.delayed
def _read_geoparquet_embeddings(
    fpath: str,
    fs: fsspec.AbstractFileSystem,
    embedding_col_names: list[str],
    filters: pc.Expression | None,
    row_mask: NDArray[np.bool_] | None,
    emb_col_shape: tuple[int, ...],
    actual_emb_shape: tuple[int, ...],
    emb_dtype: np.dtype,
) -> np.ndarray:
    table = pq.read_table(
        fpath,
        filesystem=fs,
        columns=embedding_col_names,
        filters=filters,
    )
    if row_mask is not None:
        table = table.filter(pa.array(row_mask))

    return np.stack(
        [
            _fixed_size_list_to_numpy(
                table.column(c), emb_col_shape, actual_emb_shape, emb_dtype
            )
            for c in embedding_col_names
        ],
        axis=0,
    )


def _prepare_geoparquet(
    path: str,
    bbox: BoundingBox | None,
    geom_column_name: str,
    embedding_col_names: list[str],
    emb_col_shape: tuple[int, ...],
    actual_emb_shape: tuple[int, ...],
    emb_dtype: np.dtype,
    to_epsg_4326: bool = False,
    fs: fsspec.AbstractFileSystem | None = None,
    fpath: str | None = None,
    col_meta: dict | None = None,
) -> tuple[NDArray[shapely.Geometry], da.Array]:
    if fs is None or fpath is None:
        fs, fpath = url_to_fs(path)

    if col_meta is None:
        schema = pq.read_schema(fpath, filesystem=fs)
        geo_meta = json.loads(schema.metadata[b"geo"])
        col_meta = geo_meta["columns"][geom_column_name]

    encoding = col_meta.get("encoding", "WKB")
    if encoding.upper() != "WKB":
        raise NotImplementedError(
            f"GeoParquet geometry encoding '{encoding}' is not supported (only WKB)."
        )
    file_crs = _geoparquet_file_crs(col_meta)

    # --- bbox in the file's CRS --------------------------------------------
    bbox_geom = None
    filters = None
    if bbox is not None:
        bbox_geom = _bbox_polygon_in_crs(bbox, file_crs)
        xmin, ymin, xmax, ymax = bbox_geom.bounds
        filters = _covering_bbox_filter(col_meta, xmin, ymin, xmax, ymax)

    # --- read only the geometry column eagerly for spatial indexing --------
    geom_table = pq.read_table(
        fpath,
        filesystem=fs,
        columns=[geom_column_name],
        filters=filters,
    )
    geoms = shapely.from_wkb(
        geom_table.column(geom_column_name).to_numpy(zero_copy_only=False)
    )

    row_mask: NDArray[np.bool_] | None = None
    if bbox_geom is not None:
        shapely.prepare(bbox_geom)
        mask = shapely.intersects(bbox_geom, geoms)
        if not mask.all():
            row_mask = mask
            geoms = geoms[mask]

    if to_epsg_4326 and not file_crs.equals(
        pyproj.CRS.from_epsg(4326), ignore_axis_order=True
    ):
        transformer = pyproj.Transformer.from_crs(file_crs, "EPSG:4326", always_xy=True)
        geoms = shapely.transform(geoms, transformer.transform, interleaved=False)

    geoms = shapely.normalize(geoms)

    # --- lazy embedding array backed by delayed Parquet column read --------
    emb_dim_count = (
        len(actual_emb_shape) if actual_emb_shape is not None else len(emb_col_shape)
    )
    out_shape = (len(embedding_col_names), len(geoms), *actual_emb_shape)

    if len(geoms) == 0:
        embedding_array = da.empty(
            out_shape,
            dtype=emb_dtype,
            chunks=(-1, 0, *(-1,) * emb_dim_count),
        )
    else:
        delayed_emb = _read_geoparquet_embeddings(
            fpath=fpath,
            fs=fs,
            embedding_col_names=embedding_col_names,
            filters=filters,
            row_mask=row_mask,
            emb_col_shape=emb_col_shape,
            actual_emb_shape=actual_emb_shape,
            emb_dtype=emb_dtype,
        )
        embedding_array = da.from_delayed(
            delayed_emb, shape=out_shape, dtype=emb_dtype
        ).rechunk((-1, "auto", *(-1,) * emb_dim_count))

    return geoms, embedding_array


def _get_parquet_embedding_column_names(parquet_schema: pa.Schema) -> list[str]:
    # check geom column
    # check embedding column (embedding or embeddings?)
    # check if col is correct dtype (list? what float?)

    # search for embedding column
    possible_embedding_columns = []
    col_names = [n.name for n in parquet_schema]
    possible_embedding_col_names = ["embedding", "embeddings", "emb", "embs"]
    for col_name in col_names:
        # if pos_emb_col_name in col_names:
        if any([col_name.startswith(p) for p in possible_embedding_col_names]):
            possible_embedding_columns.append(col_name)
    if len(possible_embedding_columns) == 0:
        raise Exception(
            f"Could not identify embedding column(s). They must start with either of"
            f"{','.join(possible_embedding_col_names)}"
        )

    embedding_col_names = []
    emb_shape = None
    emb_dtype = None

    for col_name in possible_embedding_columns:
        # Use .type to get the actual DataType from the pyarrow Field
        emb_col_dtype = parquet_schema.field(col_name).type

        if isinstance(emb_col_dtype, pa.FixedSizeListType):
            try:
                current_shape, current_dtype = _get_parquet_embedding_shape_and_dtype(
                    emb_col_dtype
                )
            except TypeError:
                continue

            # If this is the first FixedSizeList we've found, it sets the standard
            if not embedding_col_names:
                embedding_col_names.append(col_name)
                emb_shape = current_shape
                emb_dtype = current_dtype

            # For subsequent columns, verify they match the first one's dimensions and type
            elif current_shape == emb_shape and current_dtype == emb_dtype:
                embedding_col_names.append(col_name)
            else:
                raise Exception(
                    "All embedding columns must be the same shape and dtype"
                )

    if len(embedding_col_names) == 0:
        raise NotImplementedError(
            f"Embedding column data type must be FixedSizeList and have the same "
            f"length and dtype."
        )

    return embedding_col_names


def _get_parquet_embedding_shape_and_dtype(
    column_type: pa.DataType,
) -> tuple[tuple[int, ...], np.typing.DTypeLike]:
    """
    Extract (shape, dtype) from a nested PyArrow FixedSizeList type.

    Examples:
        fixed_size_list<float32>[224][224][3]
            -> ((224, 224, 3), np.float32)

        fixed_size_list<fixed_size_list<int16>[10]>[20]
            -> ((20, 10), np.int16)

    Raises:
        TypeError: If any level is neither FixedSizeList nor a numeric
                   primitive type.
    """
    shape: list[int] = []
    current = column_type

    while pa.types.is_fixed_size_list(current):
        shape.append(current.list_size)
        current = current.value_type

    # Only allow numeric leaf types.
    if not (pa.types.is_integer(current) or pa.types.is_floating(current)):
        raise TypeError(
            f"Expected a numeric type or FixedSizeList at every level, "
            f"but found {current}"
        )

    # Arrow numeric primitive -> NumPy dtype.
    dtype = np.dtype(current.to_pandas_dtype())

    return tuple(shape), dtype


def _load_parquet_item(
    path: str, bbox: BoundingBox | None, to_epsg_4326: bool = False
) -> xr.DataArray:
    fs, fpath = url_to_fs(path)
    parquet_schema = pq.read_schema(fpath, filesystem=fs)
    embedding_col_names = _get_parquet_embedding_column_names(parquet_schema)

    emb_col_type = parquet_schema.field(embedding_col_names[0]).type
    emb_col_shape, emb_dtype = _get_parquet_embedding_shape_and_dtype(emb_col_type)

    geo_metadata_bytes = parquet_schema.metadata.get(b"geo")
    if geo_metadata_bytes:
        geo_metadata = json.loads(geo_metadata_bytes.decode("utf-8"))
        geom_column_name = geo_metadata.get("primary_column")
    else:
        raise OpenEOException(
            "The provided parquet file is not a valid GeoParquet, as no 'geo' "
            "metadata could be found."
        )

    col_meta = geo_metadata["columns"][geom_column_name]

    actual_emb_shape = emb_col_shape
    emb_metadata_bytes = parquet_schema.metadata.get(b"emb")
    if emb_metadata_bytes:
        emb_metadata = json.loads(emb_metadata_bytes.decode("utf-8"))
        emb_metadata_shape = emb_metadata.get("emb:dimensions")
        if isinstance(emb_metadata_shape, list) and all(
            isinstance(x, int) for x in emb_metadata_shape
        ):
            actual_emb_shape = tuple(emb_metadata_shape)

    crs = "EPSG:4326" if to_epsg_4326 else _geoparquet_file_crs(col_meta)

    emb_cube_coords = {}
    geom_coords, emb_values = _prepare_geoparquet(
        path=path,
        bbox=bbox,
        geom_column_name=geom_column_name,
        embedding_col_names=embedding_col_names,
        emb_col_shape=emb_col_shape,
        actual_emb_shape=actual_emb_shape,
        emb_dtype=emb_dtype,
        to_epsg_4326=to_epsg_4326,
        fs=fs,
        fpath=fpath,
        col_meta=col_meta,
    )

    emb_cube_coords["geometry"] = geom_coords
    try:
        time_coords = [np.datetime64(x.split("_")[1], "s") for x in embedding_col_names]
        emb_cube_coords["time"] = time_coords
    except (IndexError, ValueError):
        pass

    if len(actual_emb_shape) == 1:
        emb_dims = ["embedding"]
    elif len(actual_emb_shape) == 2:
        emb_dims = ["patch", "embedding"]
    elif len(actual_emb_shape) == 3:
        emb_dims = ["patch_x", "patch_y", "embedding"]
    else:
        raise NotImplementedError(
            f"Embeddings of shape {actual_emb_shape} unsupported. Embeddings shape "
            f"must be 1D (embedding), 2D (patch, embedding), or 3D (patch_x, patch_y, "
            f"embedding)"
        )

    emb_cube = xr.DataArray(
        emb_values, dims=["time", "geometry", *emb_dims], coords=emb_cube_coords
    ).xvec.set_geom_indexes("geometry", crs=crs)
    return emb_cube


def _load_embedding_item(
    stac_item: pystac.Item,
    asset_name: str,
    bbox: BoundingBox | None,
    temporal_extent: TemporalInterval | None,
    to_epsg_4326: bool = False,
) -> xr.DataArray:
    embedding_asset = stac_item.assets[asset_name]
    media_type = embedding_asset.media_type
    path = embedding_asset.href
    time = _get_item_time(stac_item)
    time_start = stac_item.properties.get("start_datetime")
    time_end = stac_item.properties.get("end_datetime")

    # we assume that embeddings as tif or parquet are purely spatial
    # if its it zarr, it can be spatial or spatio-temporal

    # (geo)tif: does not hold embs of multiple timesteps: temp_extent is ignored
    if media_type.startswith("image/tif"):  # todo: to_epsg_4326, bbox
        footprint = shapely.from_geojson(json.dumps(stac_item.geometry))
        emb_cube = _load_tiff(path)
        emb_cube = emb_cube.expand_dims({"geometry": [footprint], "time": [time]})
        emb_cube = emb_cube.xvec.set_geom_indexes("geometry", crs="EPSG:4326")
        return emb_cube

    # parquet file:
    if media_type.startswith("application/x-parquet") or media_type.startswith(
        "application/vnd.apache.parquet"
    ):
        emb_cube = _load_parquet_item(path, bbox, to_epsg_4326)

        # assign time coords if emb_cube does not have them yet
        if "time" not in emb_cube.coords:
            time_len = emb_cube.sizes["time"]
            if time_len == 1:
                time_coords = [time]
            elif time_len == 2 and time_start is not None and time_end is not None:
                time_coords = [
                    np.datetime64(time_start, "s"),
                    np.datetime64(time_end, "s"),
                ]
            else:
                logger.warning(
                    "Could not determine time coordinates. "
                    "Assigned time coordiantes will be incorrect."
                )
                time_coords = [
                    np.datetime64("0001-01-01", "s") + np.timedelta64(i, "D")
                    for i in range(time_len)
                ]
            emb_cube = emb_cube.assign_coords({"time": time_coords})

        return emb_cube

    # zarr store
    if media_type.startswith("application/vnd.zarr"):
        emb_cube = _load_zarr(path, bbox, temporal_extent)
        return emb_cube

    # if parquet: load_parquet
    # if zarr: load_zarr
    raise TypeError(f"Loading embeddings of media-type {media_type} unsupported")


def _construct_embedding_vector_cube(
    item_arrays: list[list[xr.DataArray]],
    geom_coords: list[shapely.Geometry],
    time_coords: list[Datetime],
) -> xr.DataArray:
    # 1. Combine nested lists into a single block (defaults to time, geometry, ...)
    embedding_cube = xr.combine_nested(item_arrays, concat_dim=["time", "geometry"])

    # 2. Transpose the dimensions to match the original expected shape.
    embedding_cube = embedding_cube.transpose("time", "geometry", ...)

    # 3. Assign coordinates and indexes
    embedding_cube = embedding_cube.assign_coords(
        {"geometry": geom_coords, "time": time_coords}
    )
    embedding_cube = embedding_cube.xvec.set_geom_indexes("geometry", crs="EPSG:4326")

    return embedding_cube


def _load_embedding_collection_tif(
    items: pystac.ItemCollection,
    asset_name: str,
    max_workers: int = 16,
) -> xr.DataArray:
    # 1. Extract metadata + paths first (cheap, keeps ordering)
    loaded = []
    for stac_item in items:
        path = stac_item.assets[asset_name].href
        footprint = shapely.from_geojson(json.dumps(stac_item.geometry)).normalize()
        time = _get_item_time(stac_item)
        loaded.append({"path": path, "footprint": footprint, "time": time})

    # 2. Load all tiffs concurrently
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        emb_cubes = list(executor.map(lambda e: _load_tiff(e["path"]), loaded))

    for entry, cube in zip(loaded, emb_cubes):
        entry["cube"] = cube

    # 3. Build a lazy NaN-filled template matching the cube's dims, shape, and chunks
    template = loaded[0]["cube"]
    fill_dtype = np.result_type(*(e["cube"].dtype for e in loaded), np.float32)
    empty_cell = xr.full_like(template, np.nan, dtype=fill_dtype)

    # 4. Assemble the sparse (time, geometry) grid
    item_arrays: list[list[xr.DataArray]] = []
    time_coords = []
    geom_coords = []

    for entry in loaded:
        time = entry["time"]
        footprint = entry["footprint"]
        emb_cube = entry["cube"]

        if time not in time_coords:
            time_coords.append(time)
            time_index = len(time_coords) - 1
            item_arrays.append([empty_cell] * len(geom_coords))
        else:
            time_index = time_coords.index(time)

        footprint_index = _match_geom_in_list(geom_coords, footprint, tolerance=0.00001)
        if footprint_index is None:
            geom_coords.append(footprint)
            footprint_index = len(geom_coords) - 1
            for time_step in item_arrays:
                time_step.append(empty_cell)

        item_arrays[time_index][footprint_index] = emb_cube

    return _construct_embedding_vector_cube(item_arrays, geom_coords, time_coords)


def _crs_of(href: str) -> pyproj.CRS:
    """Extract the CRS from a GeoParquet file's 'geo' metadata."""
    fs, fpath = url_to_fs(href)
    schema = pq.read_schema(fpath, filesystem=fs)
    meta = schema.metadata or {}
    if b"geo" not in meta:
        raise OpenEOException("Non-GeoParquet files were encountered.")
    geo = json.loads(meta[b"geo"])
    col_name = geo.get("primary_column", "geometry")
    return _geoparquet_file_crs(geo["columns"][col_name])


def _proj_necessary(
    collection: pystac.Collection, items: pystac.ItemCollection, asset_name
) -> bool:
    PROJ_CODE = "proj:code"
    # --- Step 1: collection-level proj:code ---
    if PROJ_CODE in (collection.extra_fields or {}):
        return False
    summaries = collection.summaries.to_dict() if collection.summaries else {}
    if PROJ_CODE in summaries:
        return False

    # --- Step 2: item-level proj:code ---
    codes = []
    for item in items:
        if PROJ_CODE not in item.properties:
            codes = None  # not present on all items -> fall through to step 3
            break
        codes.append(item.properties[PROJ_CODE])

    if codes:  # present on every item (and at least one item)
        return len(set(codes)) != 1

    # --- Step 3: inspect geoparquet CRS ---
    crs_values = set()
    for item in items:
        asset = item.assets.get(asset_name)
        if asset is None:
            raise OpenEOException("Non-Geoparquet files were encountered.")
        crs_values.add(_crs_of(asset.href))

    return len(crs_values) != 1


def _resolve_collection_crs(
    collection: pystac.Collection,
    items: pystac.ItemCollection,
    asset_name: str,
) -> tuple[pyproj.CRS, bool]:
    """
    Determine the target CRS for a GeoParquet collection and whether items must
    be reprojected to EPSG:4326.

    Returns (target_crs, to_epsg_4326).
    """
    PROJ_CODE = "proj:code"
    wgs84 = pyproj.CRS.from_epsg(4326)

    # --- Step 1: collection-level proj:code ---
    coll_code = (collection.extra_fields or {}).get(PROJ_CODE)
    if isinstance(coll_code, str):
        return pyproj.CRS.from_user_input(coll_code), False

    summaries = collection.summaries.to_dict() if collection.summaries else {}
    summary_codes = summaries.get(PROJ_CODE)
    if isinstance(summary_codes, list):
        if len(summary_codes) == 1:
            return pyproj.CRS.from_user_input(summary_codes[0]), False
        if len(summary_codes) > 1:
            return wgs84, True

    # --- Step 2: item-level proj:code ---
    item_codes = []
    for item in items:
        if PROJ_CODE not in item.properties:
            item_codes = None
            break
        item_codes.append(pyproj.CRS.from_user_input(item.properties[PROJ_CODE]))

    if item_codes:
        first = item_codes[0]
        if all(c.equals(first, ignore_axis_order=True) for c in item_codes[1:]):
            return first, False
        return wgs84, True

    # --- Step 3: inspect GeoParquet CRS across items ---
    file_crss = []
    for item in items:
        asset = item.assets.get(asset_name)
        if asset is None:
            raise OpenEOException(
                f"Asset '{asset_name}' missing from STAC item '{item.id}'."
            )
        file_crss.append(_crs_of(asset.href))

    first = file_crss[0]
    if all(c.equals(first, ignore_axis_order=True) for c in file_crss[1:]):
        return first, False

    return wgs84, True


@dask.delayed
def _assemble_parquet_block(
    contributions: list[tuple[NDArray[np.intp], np.ndarray]],
    chunk_len: int,
    trailing_shape: tuple[int, ...],
    out_dtype: np.dtype,
    fill_value: float | int,
    has_gaps: bool,
) -> np.ndarray:
    shape = (1, chunk_len, *trailing_shape)
    block = (
        np.full(shape, fill_value, dtype=out_dtype)
        if has_gaps
        else np.empty(shape, dtype=out_dtype)
    )
    for target_cols, sub_vals in contributions:
        block[0, target_cols] = sub_vals
    return block


def _load_embedding_collection_parquet(
    collection: pystac.Collection,
    items: pystac.ItemCollection,
    asset_name: str,
    bbox: BoundingBox | None,
    geom_chunk_size: int = 10_000,
) -> xr.DataArray:
    target_crs, to_epsg_4326 = _resolve_collection_crs(collection, items, asset_name)

    def _load(item):
        cube = _load_embedding_item(item, asset_name, bbox, None, to_epsg_4326)
        if "time" not in cube.dims:
            cube = cube.expand_dims("time")
        return cube

    # Only reads lightweight WKB geometry columns; embedding reads remain delayed
    with ThreadPoolExecutor(max_workers=8) as ex:
        cubes = list(ex.map(_load, items))

    tol = 1e-5 if target_crs.is_geographic else 1e-2
    geom_index = GeometrySpatialHash(tolerance=tol)

    time_set, meta = set(), []
    for item, cube in zip(items, cubes):
        if "time" in cube.coords:
            times = [pd.Timestamp(t).to_pydatetime() for t in cube.time.values]
        else:
            times = cube.sizes["time"] * [_get_item_time(item)]
        time_set.update(times)
        g_idx = np.fromiter(
            (geom_index.get_or_add(g) for g in cube.geometry.values), dtype=np.intp
        )
        meta.append((times, g_idx, cube))

    time_coords = sorted(time_set)
    t_lookup = {t: i for i, t in enumerate(time_coords)}
    geom_coords = geom_index.geometries

    n_times = len(time_coords)
    n_geoms = len(geom_coords)

    sample = meta[0][2]
    trailing_dims = sample.dims[2:]
    trailing_shape = sample.shape[2:]

    # Track occupancy to avoid upcasting quantized integer dtypes unless gaps exist
    populated = np.zeros((n_times, n_geoms), dtype=bool)
    indexed_items: list[tuple[NDArray[np.intp], NDArray[np.intp], da.Array]] = []
    for times, g_idx, cube in meta:
        t_idx = np.array([t_lookup[t] for t in times], dtype=np.intp)
        if t_idx.size > 0 and g_idx.size > 0:
            populated[t_idx[:, None], g_idx[None, :]] = True
        item_da = cube.transpose("time", "geometry", *trailing_dims).data
        indexed_items.append((t_idx, g_idx, item_da))

    base_dtype = np.result_type(*(c.dtype for _, _, c in indexed_items))
    has_gaps = bool(n_times * n_geoms > 0 and not populated.all())

    if not has_gaps:
        out_dtype = base_dtype
        fill_value: float | int = 0
    elif np.issubdtype(base_dtype, np.floating):
        out_dtype = base_dtype
        fill_value = np.nan
    else:
        out_dtype = np.result_type(base_dtype, np.float32)
        fill_value = np.nan

    if n_times == 0 or n_geoms == 0:
        data = da.empty(
            (n_times, n_geoms, *trailing_shape),
            dtype=out_dtype,
            chunks=(1, min(n_geoms, geom_chunk_size), *trailing_shape),
        )
    else:
        block_grid: list[list[da.Array]] = []
        for t_i in range(n_times):
            row_blocks: list[da.Array] = []
            for g_start in range(0, n_geoms, geom_chunk_size):
                g_end = min(g_start + geom_chunk_size, n_geoms)
                chunk_len = g_end - g_start
                block_shape = (1, chunk_len, *trailing_shape)

                contributions = []
                for t_idx, g_idx, item_da in indexed_items:
                    t_matches = np.flatnonzero(t_idx == t_i)
                    if t_matches.size == 0:
                        continue
                    in_chunk = (g_idx >= g_start) & (g_idx < g_end)
                    if not in_chunk.any():
                        continue
                    local_rows = np.flatnonzero(in_chunk)
                    target_cols = g_idx[in_chunk] - g_start
                    # Slice only the needed timestep and rows from the item's Dask array
                    sub_da = item_da[int(t_matches[-1]), local_rows]
                    contributions.append((target_cols, sub_da))

                if not contributions:
                    row_blocks.append(
                        da.full(
                            block_shape,
                            fill_value,
                            dtype=out_dtype,
                            chunks=block_shape,
                        )
                    )
                else:
                    delayed_block = _assemble_parquet_block(
                        contributions=contributions,
                        chunk_len=chunk_len,
                        trailing_shape=trailing_shape,
                        out_dtype=out_dtype,
                        fill_value=fill_value,
                        has_gaps=has_gaps,
                    )
                    row_blocks.append(
                        da.from_delayed(
                            delayed_block, shape=block_shape, dtype=out_dtype
                        )
                    )
            block_grid.append(row_blocks)

        if n_times == 0 or n_geoms == 0:
            data = da.empty(
                (n_times, n_geoms, *trailing_shape),
                dtype=out_dtype,
                chunks=(1, min(n_geoms, geom_chunk_size), *trailing_shape),
            )
        else:
            time_rows: list[da.Array] = []
            for t_i in range(n_times):
                row_blocks: list[da.Array] = []
                for g_start in range(0, n_geoms, geom_chunk_size):
                    g_end = min(g_start + geom_chunk_size, n_geoms)
                    chunk_len = g_end - g_start
                    block_shape = (1, chunk_len, *trailing_shape)

                    contributions = []
                    for t_idx, g_idx, item_da in indexed_items:
                        t_matches = np.flatnonzero(t_idx == t_i)
                        if t_matches.size == 0:
                            continue
                        in_chunk = (g_idx >= g_start) & (g_idx < g_end)
                        if not in_chunk.any():
                            continue
                        local_rows = np.flatnonzero(in_chunk)
                        target_cols = g_idx[in_chunk] - g_start
                        sub_da = item_da[int(t_matches[-1]), local_rows]
                        contributions.append((target_cols, sub_da))

                    if not contributions:
                        row_blocks.append(
                            da.full(
                                block_shape,
                                fill_value,
                                dtype=out_dtype,
                                chunks=block_shape,
                            )
                        )
                    else:
                        delayed_block = _assemble_parquet_block(
                            contributions=contributions,
                            chunk_len=chunk_len,
                            trailing_shape=trailing_shape,
                            out_dtype=out_dtype,
                            fill_value=fill_value,
                            has_gaps=has_gaps,
                        )
                        row_blocks.append(
                            da.from_delayed(
                                delayed_block, shape=block_shape, dtype=out_dtype
                            )
                        )

                time_rows.append(da.concatenate(row_blocks, axis=1))

            data = da.concatenate(time_rows, axis=0)

    return xr.DataArray(
        data,
        dims=("time", "geometry", *trailing_dims),
        coords={"time": time_coords, "geometry": geom_coords},
    ).xvec.set_geom_indexes("geometry", crs=target_crs)


def _parse_temporal_extent(
    temp_extent: TemporalInterval | None, query_params: dict
) -> None:
    if temp_extent is None:
        return

    s = str(temp_extent.start.to_numpy()) if temp_extent.start is not None else None
    e = str(temp_extent.end.to_numpy()) if temp_extent.end is not None else None
    query_params["datetime"] = [s, e]


def _parse_spatial_extent(
    spatial_extent: BoundingBox | None, query_params: dict
) -> None:
    if spatial_extent is None:
        raise NotImplementedError("Spatial extent is needed")

    try:
        bbox_wgs84 = _reproject_bbox(spatial_extent, target_crs="EPSG:4326")
        query_params["bbox"] = [
            bbox_wgs84.west,
            bbox_wgs84.south,
            bbox_wgs84.east,
            bbox_wgs84.north,
        ]
    except Exception as e:
        raise OpenEOException(f"Unable to parse the provided spatial extent: {e}")


def _get_collection_asset_media_type(
    collection: pystac.Collection, items: pystac.ItemCollection, asset_name: str
) -> str:
    if collection.item_assets and asset_name in collection.item_assets:
        emb_data_format = collection.item_assets[asset_name].media_type
    else:
        # parse from all items
        # i = items[0].assets["a"].media_type
        emb_data_formats = [
            i.assets[asset_name].media_type
            for i in items
            if i.assets.get(asset_name) is not None
        ]
        all_same_media_type = all(emb_data_formats[0] == e for e in emb_data_formats)

        if not all_same_media_type:
            raise Exception(
                "The STAC embedding assets are not all of the same data format"
            )

        if not emb_data_formats:
            raise Exception(
                f"Could not figure out media type of embedding asset '{asset_name}'"
            )

        emb_data_format = emb_data_formats[0]

    if emb_data_format is not None:
        return emb_data_format

    raise Exception(
        "Could not figure out media type of embedding assets from STAC metadata."
    )


# parts of this function have been taken from this script
# https://github.com/Open-EO/openeo-processes-dask/blob/main/openeo_processes_dask/process_implementations/cubes/load.py
def _load_embedding_collection(
    url: str,
    collection: pystac.Collection,
    spatial_extent: BoundingBox | None = None,
    temporal_extent: TemporalInterval | None = None,
    asset_name: str = "embeddings",
) -> xr.DataArray:
    catalog_url, collection_id = stac_utils.search_for_parent_catalog(url)
    query_params = {"collections": [collection_id]}
    stac_client = pystac_client.Client.open(catalog_url)

    _parse_temporal_extent(temporal_extent, query_params)
    _parse_spatial_extent(spatial_extent, query_params)

    items = stac_client.search(**query_params).item_collection()

    if len(items) == 0:
        raise Exception(
            "Could not find any embeddings in the STAC collection for the provided "
            "spatial bounding box and/or timespan."
        )

    # figure out the data format that all assets have in common
    emb_data_format = _get_collection_asset_media_type(collection, items, asset_name)

    # use media-type specific loader
    if emb_data_format.startswith("image/tif"):
        embedding_cube = _load_embedding_collection_tif(items, asset_name)
        return embedding_cube

    if emb_data_format.startswith(
        "application/x-parquet"
    ) or emb_data_format.startswith("application/vnd.apache.parquet"):
        embedding_cube = _load_embedding_collection_parquet(
            collection, items, asset_name, spatial_extent
        )
        return embedding_cube

    # how to deal with collection of zarr-items?
    # how to deal with collectino with collection-asset?

    raise NotImplementedError(f"Cannot read embeddings of type {emb_data_format}")


def load_embeddings(
    url: str,
    spatial_extent: BoundingBox | None = None,
    temporal_extent: TemporalInterval | None = None,
    asset_name: str = "embeddings",
) -> xr.DataArray:
    stac_obj_dict = stac_utils.load_stac_json(url)

    try:
        stac_obj = pystac.read_dict(stac_obj_dict)
    except pystac.STACTypeError as e:
        raise OpenEOException("Provided URL does not point to a valid STAC object")

    # validate that STAC object implements embedding extension (any version)
    # todo: migrate to stac_obj.ext.has("emb") once emb extension is merged
    pattern = re.compile(
        r"^https://stac-extensions\.github\.io/embeddings/[^/]+/schema\.json$"
    )
    if not any(pattern.match(s) for s in stac_obj.stac_extensions):
        raise OpenEOException(
            "Provided STAC object does not implement the Embedding extension"
        )

    if isinstance(stac_obj, pystac.Item):
        datacube = _load_embedding_item(
            stac_obj, asset_name, spatial_extent, temporal_extent, False
        )
        emb_type = stac_obj.properties.get("emb:type")
    elif isinstance(stac_obj, pystac.Collection):
        datacube = _load_embedding_collection(
            url, stac_obj, spatial_extent, temporal_extent, asset_name
        )
        emb_type = stac_obj.extra_fields.get("emb:type")
    else:
        raise NotImplementedError(
            f"Loading of a STAC object of type {stac_obj.STAC_OBJECT_TYPE} is not supported"
        )
    if emb_type is not None:
        datacube.attrs["emb:type"] = emb_type

    datacube.name = None
    return datacube
