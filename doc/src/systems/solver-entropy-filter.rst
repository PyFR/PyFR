***********************
[solver-entropy-filter]
***********************

Parameterises entropy filter for shock capturing with

1. ``e-tol`` --- relative entropy tolerance:

    *float*

2. ``niters`` --- number of filter strength solver iterations:

    *int*

3. ``formulation`` --- formulation for constraints and filter kernel:

    ``nonlinear`` | ``linearised``

The filter keeps the density and pressure positive and bounds the
specific entropy from below by its local minimum, to within the
relative tolerance ``e-tol``.

Example:

.. code-block:: ini

    [solver-entropy-filter]
    e-tol = 1e-6
    niters = 8
    formulation = nonlinear

Used in the following Examples:

1. :ref:`examples:2d double mach reflection`

2. :ref:`examples:2d viscous shock tube`
