:mod:`snail.damages`
====================

.. automodule:: snail.damages
    :members:

Migrating a damage workflow
---------------------------

Use separate GeoZarr parsing and sampling when a workflow has already made
one shared split layer for several hazard grids. To create splits and
attribute a single hazard cube in one pass, provide the feature path to
`snail.overlay` so the resulting Arrow stream retains the raster dimensions.

.. code-block:: python

    import xarray as xr
    from snail.damages import summarise_direct_damages
    from snail.io import read_split_dataset, write_split_dataset
    from snail.measurement import measure_geometries
    from snail.operations import overlay

    hazard = xr.open_zarr("flood.zarr")
    depth = hazard["depth"].assign_attrs({**hazard.attrs, **hazard["depth"].attrs})
    write_split_dataset(
        overlay("roads.gpq", {"intensity": depth}),
        "splits.gpq",
        "intensity.zarr",
        id_column="asset_id",
        coords=["asset_type"],
    )
    pieces, exposure = read_split_dataset("splits.gpq")
    length_m, _ = measure_geometries(pieces.geometry)
    exposure["quantity"] = ("split", length_m / 1_000)

    # Zero outside this grid. Leave unknown depths within the grid as NaN.
    exposure["intensity"] = exposure.intensity.where(exposure.cell_i_0 >= 0, 0)
    result = summarise_direct_damages(
        exposure,
        models=road_models,  # one DamageModel per asset type, cost per kilometre
        by="asset_type",
        event_dim="return_period",
        key_namespace="roads",
        nan="propagate",
        seed=42,
        keep_total_samples=True,
    ).compute()

Keep any hazard-coverage flag from the source when an entire case may be
absent. An asset split outside the grid and a scenario absent from the hazard
cube represent different conditions. Apply the source coverage flag before
computing damage summaries.

For batch-by-batch measurement, regroup adjacent Arrow batches so each
asset's pieces reach :func:`snail.measurement.measure_splits` together.
:func:`snail.splitting.split_stream` can place parts of the same feature in
successive batches. Keeping those parts together gives the measurement
helper the full asset measure and piece count.

With a common seed, ``key_namespace`` identifies the same assets across
hazard calls. ``systemic_key`` controls the shared curve-choice and systemic
cost draws independently of those asset identifiers.
