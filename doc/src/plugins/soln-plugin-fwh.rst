*****************
[soln-plugin-fwh]
*****************

Use the three-dimensional convective Ffowcs Williams--Hawkings
equation to compute the far field acoustic pressure generated within a
uniformly moving medium.  An advance-time formulation accounts for
finite propagation delays across the integration surface and writes
complete reception-time samples to an HDF5 dataset.  Each record
stores a common uniform clock ``t`` alongside the observer pressures
``samples``; the physical reception time for each observer is
``t[:, None] + dset.attrs['t_offset']``.

#. ``dt`` --- time step between samples and output reception bins:

    *float*

#. ``file`` --- HDF5 output file path; should the dataset already
   exist it will be appended to:

    *string*

#. ``file-dataset`` --- dataset path within the HDF5 file:

    *string*

#. ``file-reset`` --- if to clear any existing output when starting a
   new simulation; restarts always append:

    *boolean*

#. ``surface`` --- a region the surface of which is sampled for the
   FWH solver; either a boundary as ``bc/name``, a brace enumeration
   of boundaries as ``bc/{a, b}``, or a combination of the geometric
   shapes specified in :ref:`user_guide:regions`.  Geometric and tag
   regions sample interior fluid faces only, excluding mesh boundaries
   so closed permeable surfaces must lie strictly inside the fluid
   domain and extending past a boundary leaves that side open.  Wall
   boundaries enforce impermeability and neglect viscous stresses;
   non-wall ``bc/...`` surfaces assume outer domain boundaries:

   ``bc/name`` | ``tag/name`` | ``shape(args, ...)``

#. ``quad-deg`` --- degree of surface quadrature rule:

    *int*

#. ``quad-pts-{etype}`` --- name of surface quadrature rule (optional):

    *string*

#. ``observer-pts`` --- the observation points in the far field at
   which noise is evaluated; these may not lie on the surface itself:

   ``[(x, y, z), (x, y, z), ...]``

#. ``rho, u, v, w, p`` --- the constant far field properties of the
   flow, with the far field sound speed following from the equation
   of state:

    *float*

Example:

.. code-block:: ini

    [soln-plugin-fwh]
    file = fwh.h5
    file-dataset = fwh
    surface = box((1, -5, -5), (10, 5, 5))
    quad-deg = 6
    dt = 1e-2
    observer-pts = [(1, 10, 0), (1, 30, 0), (1, 100, 0), (1, 300, 0)]

    rho = 1
    u = 1
    v = 0
    w = 0
    p = 10
