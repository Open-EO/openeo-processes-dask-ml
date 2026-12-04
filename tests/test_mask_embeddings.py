import numpy as np
import pytest
import shapely
import xarray as xr
import xvec
from dask import array as da
from openeo_processes_dask.process_implementations.exceptions import DimensionMismatch

from openeo_processes_dask_ml.process_implementations import mask_embeddings

TEST_REPLACEMENT_VALUES = (None, 100, 3.14)


@pytest.fixture
def raster_emb_cube():
    x = xr.DataArray(
        da.ones((2, 3, 4, 5)),
        dims=["time", "x", "y", "embedding"],
        coords={
            "x": [1, 2, 3],
            "y": [1, 2, 3, 4],
            "time": ["2024-01-01", "2024-01-02"],
        },
    )
    return x


@pytest.fixture
def raster_emb_cube_patch():
    x = xr.DataArray(
        da.ones((2, 3, 4, 5, 5)),
        dims=["time", "x", "y", "patch", "embedding"],
        coords={
            "x": [1, 2, 3],
            "y": [1, 2, 3, 4],
            "time": ["2024-01-01", "2024-01-02"],
        },
    )
    return x


@pytest.fixture
def raster_emb_cube_patch_xy():
    x = xr.DataArray(
        da.ones((2, 3, 4, 5, 5, 5)),
        dims=["time", "x", "y", "patch_x", "patch_y", "embedding"],
        coords={
            "x": [1, 2, 3],
            "y": [1, 2, 3, 4],
            "time": ["2024-01-01", "2024-01-02"],
        },
    )
    return x


@pytest.fixture
def raster_mask_no_temporal():
    x = xr.DataArray(
        da.array([[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]]),
        dims=["x", "y"],
        coords={"x": [1, 2, 3], "y": [1, 2, 3, 4]},
    )
    return x


@pytest.fixture
def raster_mask_temporal():
    x = xr.DataArray(
        np.array(
            [
                [[1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            ]
        ),
        dims=["time", "x", "y"],
        coords={
            "x": [1, 2, 3],
            "y": [1, 2, 3, 4],
            "time": ["2024-01-01", "2024-01-02"],
        },
    )
    return x


@pytest.fixture
def geoms():
    return [shapely.Point(0, i) for i in range(12)]


@pytest.fixture
def vector_emb_cube(geoms: list[shapely.Point]):
    x = xr.DataArray(
        da.ones((2, 12, 5)),
        dims=["time", "geometry", "embedding"],
        coords={
            "geometry": geoms,
            "time": ["2024-01-01", "2024-01-02"],
        },
    ).xvec.set_geom_indexes("geometry", 4326)
    return x


@pytest.fixture
def vector_emb_cube_patch(geoms: list[shapely.Point]):
    x = xr.DataArray(
        da.ones((2, 12, 5, 5)),
        dims=["time", "geometry", "patch", "embedding"],
        coords={
            "geometry": geoms,
            "time": ["2024-01-01", "2024-01-02"],
        },
    ).xvec.set_geom_indexes("geometry", 4326)
    return x


@pytest.fixture
def vector_emb_cube_patch_xy(geoms: list[shapely.Point]):
    x = xr.DataArray(
        da.ones((2, 12, 5, 5, 5)),
        dims=["time", "geometry", "patch_x", "patch_y", "embedding"],
        coords={"geometry": geoms, "time": ["2024-01-01", "2024-01-02"]},
    ).xvec.set_geom_indexes("geometry", 4326)
    return x


@pytest.fixture
def vector_mask_no_temporal(geoms: list[shapely.Point]):
    x = xr.DataArray(
        da.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0]),
        dims=["geometry"],
        coords={"geometry": geoms},
    ).xvec.set_geom_indexes("geometry", 4326)
    return x


@pytest.fixture
def vector_mask_temporal(geoms: list[shapely.Point]):
    x = xr.DataArray(
        np.array(
            [
                [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            ]
        ),
        dims=["time", "geometry"],
        coords={
            "geometry": geoms,
            "time": ["2024-01-01", "2024-01-02"],
        },
    ).xvec.set_geom_indexes("geometry", 4326)
    return x


def assert_dimensions_remain_unchanged(
    reference_cube: xr.DataArray, new_cube: xr.DataArray
):
    assert reference_cube.dims == new_cube.dims
    assert reference_cube.shape == new_cube.shape
    xr.testing.assert_identical(reference_cube.coords, new_cube.coords)


def assert_nan_count(
    masked_cube: xr.DataArray,
    replacement_value: None | float | int,
    expected_replacement_count: int,
    nonmasked_value: int,
):
    values = masked_cube.values
    if replacement_value is None:
        assert np.count_nonzero(np.isnan(values)) == expected_replacement_count
    else:
        assert (
            np.count_nonzero(values == replacement_value) == expected_replacement_count
        )
    assert (
        np.count_nonzero(values == nonmasked_value)
        == values.size - expected_replacement_count
    )


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_raster_no_temporal(
    raster_emb_cube: xr.DataArray, raster_mask_no_temporal: xr.DataArray, replacement
):
    x = mask_embeddings(raster_emb_cube, raster_mask_no_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(raster_emb_cube, x)

    x = x.compute()
    assert_nan_count(x, replacement, 40, 1)


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_raster_temporal(
    raster_emb_cube: xr.DataArray, raster_mask_temporal: xr.DataArray, replacement
):
    x = mask_embeddings(raster_emb_cube, raster_mask_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(raster_emb_cube, x)

    x = x.compute()
    assert_nan_count(x, replacement, 20, 1)


# test with patch


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_raster_patch_no_temporal(
    raster_emb_cube_patch: xr.DataArray,
    raster_mask_no_temporal: xr.DataArray,
    replacement,
):
    x = mask_embeddings(raster_emb_cube_patch, raster_mask_no_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(raster_emb_cube_patch, x)

    x = x.compute()
    assert_nan_count(x, replacement, 200, 1)


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_raster_patch_temporal(
    raster_emb_cube_patch: xr.DataArray, raster_mask_temporal: xr.DataArray, replacement
):
    x = mask_embeddings(raster_emb_cube_patch, raster_mask_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(raster_emb_cube_patch, x)

    x = x.compute()
    assert_nan_count(x, replacement, 100, 1)


# test with patch_x/patch_y


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_raster_patch_xy_no_temporal(
    raster_emb_cube_patch_xy: xr.DataArray,
    raster_mask_no_temporal: xr.DataArray,
    replacement,
):
    x = mask_embeddings(raster_emb_cube_patch_xy, raster_mask_no_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(raster_emb_cube_patch_xy, x)

    x = x.compute()
    assert_nan_count(x, replacement, 1000, 1)


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_raster_patch_xy_temporal(
    raster_emb_cube_patch_xy: xr.DataArray,
    raster_mask_temporal: xr.DataArray,
    replacement,
):
    x = mask_embeddings(raster_emb_cube_patch_xy, raster_mask_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(raster_emb_cube_patch_xy, x)

    x = x.compute()
    assert_nan_count(x, replacement, 500, 1)


# test with geom/e, geom/patchx/patchy, geom/patch


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_vector_no_temporal(
    vector_emb_cube: xr.DataArray, vector_mask_no_temporal: xr.DataArray, replacement
):
    x = mask_embeddings(vector_emb_cube, vector_mask_no_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(vector_emb_cube, x)

    x = x.compute()
    assert_nan_count(x, replacement, 40, 1)


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_vector_temporal(
    vector_emb_cube: xr.DataArray, vector_mask_temporal: xr.DataArray, replacement
):
    x = mask_embeddings(vector_emb_cube, vector_mask_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(vector_emb_cube, x)

    x = x.compute()
    assert_nan_count(x, replacement, 20, 1)


# test with patch


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_vector_patch_no_temporal(
    vector_emb_cube_patch: xr.DataArray,
    vector_mask_no_temporal: xr.DataArray,
    replacement,
):
    x = mask_embeddings(vector_emb_cube_patch, vector_mask_no_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(vector_emb_cube_patch, x)

    x = x.compute()
    assert_nan_count(x, replacement, 200, 1)


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_vector_patch_temporal(
    vector_emb_cube_patch: xr.DataArray, vector_mask_temporal: xr.DataArray, replacement
):
    x = mask_embeddings(vector_emb_cube_patch, vector_mask_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(vector_emb_cube_patch, x)

    x = x.compute()
    assert_nan_count(x, replacement, 100, 1)


# test with patch_x/patch_y


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_vector_patch_xy_no_temporal(
    vector_emb_cube_patch_xy: xr.DataArray,
    vector_mask_no_temporal: xr.DataArray,
    replacement,
):
    x = mask_embeddings(vector_emb_cube_patch_xy, vector_mask_no_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(vector_emb_cube_patch_xy, x)

    x = x.compute()
    assert_nan_count(x, replacement, 1000, 1)


@pytest.mark.parametrize("replacement", TEST_REPLACEMENT_VALUES)
def test_vector_patch_xy_temporal(
    vector_emb_cube_patch_xy: xr.DataArray,
    vector_mask_temporal: xr.DataArray,
    replacement,
):
    x = mask_embeddings(vector_emb_cube_patch_xy, vector_mask_temporal, replacement)
    assert isinstance(x.data, da.Array)
    assert_dimensions_remain_unchanged(vector_emb_cube_patch_xy, x)

    x = x.compute()
    assert_nan_count(x, replacement, 500, 1)


def test_incompatible_cubes(
    raster_emb_cube: xr.DataArray,
    vector_emb_cube: xr.DataArray,
    vector_mask_no_temporal: xr.DataArray,
    raster_mask_no_temporal: xr.DataArray,
):
    with pytest.raises(DimensionMismatch):
        mask_embeddings(raster_emb_cube, vector_mask_no_temporal)
    with pytest.raises(DimensionMismatch):
        mask_embeddings(vector_emb_cube, raster_mask_no_temporal)
