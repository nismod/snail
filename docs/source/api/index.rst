API reference
=============

The functions most work needs are importable from the ``snail`` package:
:func:`snail.overlay <snail.operations.overlay>`, :func:`snail.split <snail.operations.split>`, :class:`snail.GridDefinition <snail.grid.GridDefinition>`,
:class:`snail.RasterSampler <snail.sampling.RasterSampler>` and :func:`snail.sample_cells <snail.sampling.sample_cells>`, and the damage
functions. Each is documented in the module that defines it.

Splitting and overlays
----------------------

.. toctree::
    :maxdepth: 1

    snail.operations
    snail.grid
    snail.rasters
    snail.sampling
    snail.tensors
    snail.measurement

Damages and networks
--------------------

.. toctree::
    :maxdepth: 1

    snail.damages
    snail.damage_library
    snail.routing

Reading and writing
-------------------

.. toctree::
    :maxdepth: 1

    snail.io

Lower level
-----------

.. toctree::
    :maxdepth: 1

    snail.splitting
    snail.intersection
    snail.core.intersections
