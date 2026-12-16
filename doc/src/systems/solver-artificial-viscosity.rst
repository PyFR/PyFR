*****************************
[solver-artificial-viscosity]
*****************************

Parameterises artificial viscosity for shock capturing with

1. ``max-artvisc`` --- maximum artificial viscosity coefficient:

    *float* (default ``0.5``)

2. ``s0`` --- sensor cut-off:

    *float* (default ``0.01``)

3. ``kappa`` --- sensor range:

    *float* (default ``1.5``)

Example:

.. code-block:: ini

    [solver-artificial-viscosity]
    max-artvisc = 0.5
