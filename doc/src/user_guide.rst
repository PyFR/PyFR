**********
User Guide
**********

For information on how to install PyFR see :ref:`installation:installation`.

.. _running-pyfr:

Running PyFR
============

PyFR |release| uses three distinct file formats:

#. .ini --- configuration file
#. .pyfrm --- mesh file
#. .pyfrs --- solution file

The following core commands are available from the ``pyfr`` program:

pyfr import
   Convert a `Gmsh <https://gmsh.info/>`_ .msh file into a PyFR
   .pyfrm file.  Example:

   .. code-block:: shell

       pyfr import mesh.msh mesh.pyfrm

pyfr partition
   Handles mesh partitioning.

   pyfr partition add
      Adds a new partitioning to mesh.  Example:

      .. code-block:: shell

          pyfr partition add mesh.pyfrm 10 ten_parts

      Here, ``ten_parts`` is the *name* of the partitioning and is an
      arbitrary identifier.  If no name is provided it defaults to the
      number of parts.

      For mixed grids one must include the ``-e`` flag followed by
      weights for each element type, or the ``balanced`` argument.
      Further details can be found in the
      :ref:`performance guide <perf mixed grids>`.

      Element region tags can also influence the partitioning via the
      ``-r`` flag.  See :ref:`perf region tags` for details.

   pyfr partition reconstruct
      Reconstructs a partitioning from a solution file.  Example:

      .. code-block:: shell

          pyfr partition reconstruct mesh.pyfrm soln.pyfrs part_name

   pyfr partition list
      Lists partitionings in a mesh.  Example:

      .. code-block:: shell

          pyfr partition list mesh.pyfrm

   pyfr partition info
      Shows information about a specific partitioning in a mesh.
      Example:

      .. code-block:: shell

          pyfr partition info mesh.pyfrm ten_parts

   pyfr partition remove
      Deletes a partitioning from a mesh.  Example:

      .. code-block:: shell

          pyfr partition remove mesh.pyfrm ten_parts

pyfr run
   Start a new PyFR simulation.  Example:

   .. code-block:: shell

       pyfr run -b openmp mesh.pyfrm configuration.ini

pyfr restart
   Restart a PyFR simulation from an existing solution file.  Example:

   .. code-block:: shell

       pyfr restart -b openmp mesh.pyfrm solution.pyfrs

   It is also possible to restart with a different configuration file.
   Example:

   .. code-block:: shell

       pyfr restart -b openmp mesh.pyfrm solution.pyfrs configuration.ini

pyfr export
   Convert a PyFR ``.pyfrs`` file into an unstructured VTK ``.vtu`` or
   ``.pvtu`` file.

   By default volume, boundary, and spanwise exports are written on a
   continuous grid: duplicate vertices within each output piece are
   removed and point data at shared vertices is averaged.  To emit the
   discontinuous FR representation instead, pass ``--discontinuous``.

   pyfr export volume
      Exports a volume grid.  If ``--eopt=order:n`` is provided then
      PyFR elements are converted where possible to high-order VTK
      elements.  Example:

      .. code-block:: shell

          pyfr export volume --eopt=order:4 mesh.pyfrm solution.pyfrs solution.vtu

      If a ``--eopt=divisor:n`` flag is provided with an integer
      argument then elements are subdivided into linear VTK cells.
      Example:

      .. code-block:: shell

          pyfr export volume --eopt=divisor:4 mesh.pyfrm solution.pyfrs solution.vtu

      By default elements are converted to high-order VTK cells which
      are exported, where the order of the cells is equal to the order
      of the solution data in the file.

      Additionally, by default, all of the fields in the solution file
      will be exported. If only a specific field is desired this can be
      specified with the ``-f`` flag; for example ``-f density -f
      velocity`` will only export the *density* and *velocity* fields.
      The fields a file provides, including any derived statistics and
      postprocessing quantities, can be enumerated by passing
      ``--list-fields`` in place of an output file.  Fields which are
      not requested are, where possible, neither computed nor loaded.

   pyfr export boundary
      Exports one of more boundaries.  Example:

      .. code-block:: shell

          pyfr export boundary mesh.pyfrm solution.pyfrs solution.vtu lower_wall upper_wall

      Each name may also be a brace enumeration such as
      ``'{le, te, ps, ss}'``; note the quotes, which prevent the shell
      from expanding the braces itself.  Boundary export is only
      supported for 3D grids.

   pyfr export mesh
      Exports a bare mesh, without any solution data.  Example:

      .. code-block:: shell

          pyfr export mesh mesh.pyfrm mesh.vtu

      By default the order of the output cells is equal to that of the
      shape points in the mesh; this can be overridden with the
      ``--eopt=order:n`` and ``--eopt=divisor:n`` flags.

      Providing a configuration file with ``--cfg`` also outputs the
      mesh quality fields *scaled-jacobian*, *jacobian-variation*,
      *element-volume*, *mesh-scale*, *aspect-ratio*, and
      *size-ratio* as cell data.  These are the per-element
      quantities summarised by ``pyfr mesh``, and are defined there.
      Example:

      .. code-block:: shell

          pyfr export mesh --cfg config.ini mesh.pyfrm mesh.vtu

      A subset can be selected with ``-f``.

   pyfr export spanwise
      Exports a spanwise average of a 3D grid to a 2D VTK grid.
      Example:

      .. code-block:: shell

          pyfr export spanwise --eopt=periodic:0 mesh.pyfrm solution.pyfrs solution.vtu

      For extruded ``hex``/``pri`` meshes the exporter follows the mesh
      columns exactly.  For other 3D meshes a boundary or periodic face
      set can be used as the output topology and the volume is sampled
      at spanwise stations:

      .. code-block:: shell

          pyfr export spanwise --eopt=boundary:wall1,wall2 --eopt=nstations:16 mesh.pyfrm solution.pyfrs solution.vtu

   pyfr export stl
      Exports one or more STL surfaces.  Example:

      .. code-block:: shell

          pyfr export stl mesh.pyfrm solution.pyfrs solution.stl teapot

      The STL surfaces must have already been added to the mesh with
      ``pyfr region add``.

      If an ``--eopt=subdiv:spherigon`` flag is provided then the STL
      mesh will be smoothed using C1 spherigon interpolation.  This
      uses angle-weighted vertex normals to lift subdivided points
      onto curved tangent planes, yielding a smoother surface.  By
      default, linear subdivision is used.  Example:

      .. code-block:: shell

          pyfr export stl --eopt=divisor:4 --eopt=subdiv:spherigon mesh.pyfrm solution.pyfrs solution.stl teapot

   All export commands accept ``--postproc name`` (which may be
   repeated) to compute and write derived fields such as Mach number,
   vorticity, and skin friction.  Some plugins read configuration
   parameters from sections named ``[postproc-plugin-name]``; by
   default these are read from the solution file's embedded config,
   but an alternative INI file may be provided via ``--cfg``.  See
   :doc:`plugins/postproc-plugins` for the list of available plugins
   and their parameters.

   All of the export commands also support a *batch* processing mode
   wherein the list of input solution files and output files are read in
   from disk.  This option is activated by passing ``-`` for the
   solution file and output file.  By default, the file is taken to be
   *stdin* although this can be overridden with the ``--batchfile``
   option.  Example:

   .. code-block:: shell

       for f in *.pyfrs; do echo "$f ${f%.pyfrs}.vtu"; done | pyfr -p export volume mesh.pyfrm - -

   This command will export each solution file in the current directory
   to a VTU file.

pyfr region
   Handles STL region processing.

   pyfr region add
      Adds an STL region to the mesh.  Example:

      .. code-block:: shell

          pyfr region add mesh.pyfrm teapot.stl teapot

   pyfr region list
      Lists the STL regions in the mesh.  Example:

      .. code-block:: shell

          pyfr region list mesh.pyfrm

   pyfr region remove
      Removes an STL region from the mesh.  Example:

      .. code-block:: shell

          pyfr region remove mesh.pyfrm teapot

pyfr upgrade
   Upgrade a mesh (``.pyfrm``) or solution (``.pyfrs``) file from an
   older format version to the latest.  Example:

   .. code-block:: shell

       pyfr upgrade old-mesh.pyfrm new-mesh.pyfrm

   If no output file is given the upgrade is performed in-place:

   .. code-block:: shell

       pyfr upgrade mesh.pyfrm

   The upgrade is atomic; a temporary file is written first and only
   renamed on success.  Currently the following upgrades are supported:

   - **Mesh v1 to v2** --- adds element colouring data.
   - **Solution v1 to v2** --- converts flat solution arrays to the
     compound dtype format with field groups and per-element partition
     IDs.

   If the file is already at the latest version an error is raised.

pyfr resample
   Resample a solution from one mesh onto another using point cloud
   interpolation.  This is useful for initialising a simulation on a
   new mesh from an existing solution, including across different
   element types and polynomial orders.  Example:

   .. code-block:: shell

       pyfr resample src.pyfrm src.pyfrs tgt.pyfrm tgt.ini tgt.pyfrs

   By default the ``weno`` (point cloud WENO) interpolator is used.
   The polynomial degree and stencil size are automatically derived
   from the source solution order: the central degree is set to
   min(*p*, 3) where *p* is the source polynomial order, and the
   stencil size is chosen to keep the least-squares system roughly
   3x overdetermined.  These defaults can be overridden with the
   ``--iopt`` flag.  For example, to use TENO mode with a quartic
   central fit:

   .. code-block:: shell

       pyfr resample src.pyfrm src.pyfrs tgt.pyfrm tgt.ini tgt.pyfrs \
           --iopt mode:teno --iopt degree:4

   The ``-i`` flag selects the interpolation method (default:
   ``weno``).  The available interpolators are:

   ``idw``
      Inverse distance weighting.

   ``weno``
      Point cloud WENO interpolation.  Multiple overlapping polynomial
      stencils are fitted and combined with nonlinear WENO-Z or TENO
      weights to suppress oscillations near discontinuities.

   Options for ``idw``:

   ``n``
      Number of nearest neighbours (default: 2\ :sup:`ndims`).

   ``rho``
      Distance exponent (default: ndims + 1).

   Options for ``weno``:

   ``degree``
      Central stencil polynomial degree (default: auto from source
      order, capped at 3).

   ``sub-degree``
      Directional sub-stencil polynomial degree (default: degree - 1,
      minimum 1).

   ``n``
      Number of nearest neighbours (default: auto, at least
      3x the number of monomial terms).

   ``nsub``
      Number of directional sub-stencils (default: 2\ :sup:`ndims`).

   ``mode``
      Nonlinear weighting scheme; ``wenoz`` (default) or ``teno``.

   ``q``
      WENO weight exponent (default: 4).

   ``gamma0``
      Ideal weight for the central stencil (default: 0.85).

   ``ct``
      TENO cut-off threshold (default: 1.0e-3).

   ``cond``
      Condition number threshold for rejecting stencils
      (default: 1.0e8).

   ``dir-bias``
      Directional bias factor for sub-stencil selection
      (default: 2.5).

   ``rho``
      IDW fallback distance exponent (default: ndims + 1).

   If the mesh has been partitioned, a partitioning can be specified
   with the ``-P`` flag.

pyfr mesh
   Analyse mesh quality.  Example:

   .. code-block:: shell

       pyfr mesh mesh.pyfrm config.ini

   This outputs statistics on the scaled Jacobian, mesh scale,
   aspect ratio, and element volume for each element type.  The mesh
   scale is the smallest width of an element normal to its faces and
   the aspect ratio is its largest such width over its smallest.  The
   mesh scale is particularly useful for estimating CFL-limited time
   steps.

   For each element type the number of curved elements is reported.
   When curved elements are present, a separate *Scaled Jacobian
   (curved)* section is shown with statistics and a histogram
   filtered to just the curved population.  The scaled Jacobian is
   defined pointwise as det(J) divided by the product of the norms of
   the tangent vectors, minimised over the element.  It measures how
   close the tangent basis is to being orthogonal and lies in
   [-1, 1].  A value of 1 indicates a mapping whose tangent vectors
   are mutually orthogonal, values approaching 0 indicate a sheared
   or collapsing element, and negative values indicate an inverted
   element.  The measure is invariant to stretching, so a legitimate
   boundary-layer cell with a very large aspect ratio still scores 1;
   only genuine shear or degeneracy reduces it.

   The summary section includes the minimum scaled Jacobian among
   curved elements, which is highlighted when it falls below the
   threshold.  This makes it straightforward to determine whether
   curvature is the dominant source of mesh quality issues.

   When enabled (the default), the command also reports the
   *neighbour size ratio* for each element: the ratio of
   volume-based characteristic lengths between an element and its
   worst face-connected neighbour.  A value of 1 means all
   neighbours are the same size; large values indicate abrupt mesh
   grading.  This check works under MPI---element sizes are
   exchanged across partition boundaries so the result is
   independent of the number of ranks.

   To visualise these quantities pass the same configuration file to
   ``pyfr export mesh --cfg``.

   Optional arguments:

   ``--order``
      Override the polynomial order from the configuration file.

   ``--worst N``
      Show the N worst elements by scaled Jacobian, mesh scale,
      and neighbour size ratio.

   ``--jac-thresh J``
      Scaled Jacobian threshold (default 0.5).

   ``--ar-thresh AR``
      Aspect ratio threshold (default 20).

   ``--nsr-thresh NSR``
      Neighbour size ratio threshold (default 5).  Set to 0 to
      disable neighbour size ratio checking (avoids building mesh
      connectivity).

   ``--json``
      Output results as JSON for scripting.

The ``run``, ``restart``, ``resample``, ``mesh``, and ``export`` core
commands can be run in parallel.  The ``tavg merge``, ``sampler add``,
``sampler sample``, and ``ascent render`` plugin commands are also
MPI-capable.  To run a command in parallel prefix ``pyfr`` with
``mpiexec -n <cores/devices>``.

Except for ``tavg merge``, these commands require a mesh partitioning
with the same number of parts as MPI ranks.  The ``run``, ``restart``,
``resample``, ``mesh``, ``export``, ``sampler add``, and ``sampler
sample`` commands accept ``-P name`` to select a partitioning explicitly.
The ``ascent render`` command selects a partitioning by rank count.

MPI Distribution
----------------

MPICH is the recommended MPI distribution for use with PyFR.

When using OpenMPI the ``-p`` progress flag will not function correctly
in parallel.  This is because OpenMPI buffers output into complete
lines before forwarding it, which breaks the ANSI escape sequences
used by the progress bar.  To work around this, pass the ``--output``
flag to ``mpiexec`` as:

.. code-block:: shell

    mpiexec --output :raw -n <cores/devices> pyfr -p ...

The ``:raw`` qualifier instructs OpenMPI to forward output as it is
received, without line buffering.

.. _configuration-file:

Configuration File (.ini)
=========================

The .ini configuration file parameterises the simulation. It is written
in the `INI <https://en.wikipedia.org/wiki/INI_file>`_ format.
Parameters are grouped into sections. The roles of each section and
their associated parameters are described below. Note that both ``;``
and ``#`` may be used as comment characters.  Additionally, all
parameter values support environment variable expansion.

Backends
--------

These sections detail how the solver will be configured for a range of
different hardware platforms. If a hardware specific backend section is
omitted, then PyFR will fall back to built-in default settings.

.. toctree::
   :maxdepth: 3

   backends/backend.rst
   backends/backend-cuda.rst
   backends/backend-hip.rst
   backends/backend-metal.rst
   backends/backend-opencl.rst
   backends/backend-openmp.rst

Systems
-------

These sections setup and control the physical system being solved, as
well as characteristics of the spatial and temporal schemes to be used.

.. toctree::
   :maxdepth: 3

   systems/constants.rst
   systems/solver.rst
   systems/solver-time-integrator.rst
   systems/solver-entropy-filter.rst
   systems/solver-artificial-viscosity.rst
   systems/solver-interfaces.rst

Boundary and Initial Conditions
-------------------------------

These sections allow users to set the boundary and initial
conditions of calculations.

.. toctree::
   :maxdepth: 3

   boundary-initial-conditions/soln-bcs.rst
   boundary-initial-conditions/soln-ics.rst

Nodal Point Sets
----------------

Solution point sets must be specified for each element type that is used
and flux point sets must be specified for each interface type that is
used. If anti-aliasing is enabled then quadrature point sets for each
element and interface type that is used must also be specified. For
example, a 3D mesh comprised only of prisms requires a solution point
set for prism elements and flux point sets for quadrilateral and
triangular interfaces.

.. toctree::
   :maxdepth: 3

   nodal-point-sets/solver-interfaces-line.rst
   nodal-point-sets/solver-interfaces-quad.rst
   nodal-point-sets/solver-interfaces-tri.rst
   nodal-point-sets/solver-elements-quad.rst
   nodal-point-sets/solver-elements-tri.rst
   nodal-point-sets/solver-elements-hex.rst
   nodal-point-sets/solver-elements-tet.rst
   nodal-point-sets/solver-elements-pri.rst
   nodal-point-sets/solver-elements-pyr.rst

Plugins
-------

Plugins allow for powerful additional functionality to be swapped in and
out. There are two classes of plugin available; solution plugins which
are prefixed by ``soln-`` and solver plugins which are prefixed by
``solver-``. It is possible to create multiple instances of the same
solution plugin by appending a suffix, for example:

.. code-block:: ini

    [soln-plugin-writer]
    ...

    [soln-plugin-writer-2]
    ...

    [soln-plugin-writer-three]
    ...

Certain plugins also expose functionality via a CLI, which can
be invoked independently of a PyFR run.

Solution Plugins
^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 3

   plugins/soln-plugin-ascent.rst
   plugins/soln-plugin-dtstats.rst
   plugins/soln-plugin-fluid-force.rst
   plugins/soln-plugin-fwh.rst
   plugins/soln-plugin-integrate.rst
   plugins/soln-plugin-nancheck.rst
   plugins/soln-plugin-pseudostats.rst
   plugins/soln-plugin-residual.rst
   plugins/soln-plugin-sampler.rst
   plugins/soln-plugin-tavg.rst
   plugins/soln-plugin-writer.rst

Solver Plugins
^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 3

   plugins/solver-plugin-nirf.rst
   plugins/solver-plugin-source.rst
   plugins/solver-plugin-turbulence.rst

Post-processing Plugins
^^^^^^^^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 3

   plugins/postproc-plugins.rst

Triggers
^^^^^^^^

.. toctree::
   :maxdepth: 3

   plugins/triggers.rst

Regions
^^^^^^^

Certain plugins are capable of performing operations on a subset of the
elements inside the domain.  One means of constructing these element
subsets is through parameterised regions.  Note that an element is
considered part of a region if *any* of its shape points are found to be
contained within the region.  A consequence of this is that a region may
not strictly enclose a shape; this can be resolved through the
`region-expand` directive. Supported regions:

Rectangular cuboid ``box(x0, x1)``
  A rectangular cuboid defined by two diametrically opposed vertices.
  Valid in both 2D and 3D.

Conical frustum ``conical_frustum(x0, x1, r0, r1)``
  A conical frustum whose end caps are at *x0* and *x1* with radii
  *r0* and *r1*, respectively. Only valid in 3D.

Cone ``cone(x0, x1, r)``
  A cone of radius *r* whose centre-line is defined by *x0* and *x1*.
  Equivalent to ``conical_frustum(x0, x1, r, 0)``. Only valid in 3D.

Cylinder ``cylinder(x0, x1, r)``
  A circular cylinder of radius *r* whose centre-line is defined by
  *x0* and *x1*. Equivalent to ``conical_frustum(x0, x1, r, r)``.
  Only valid in 3D.

Cartesian ellipsoid ``ellipsoid(x0, a, b, c)``
  An ellipsoid centred at *x0* with Cartesian coordinate axes whose
  extents in the *x*, *y*, and *z* directions are given by *a*, *b*,
  and *c*, respectively. Only valid in 3D.

Sphere ``sphere(x0, r)``
  A sphere centred at *x0* with a radius of *r*. Equivalent to
  ``ellipsoid(x0, r, r, r)``. Only valid in 3D.

Plane ``plane(x0, n)``
  A plane defined by a point *x0* on the plane and a normal vector *n*.
  Selects all elements whose shape points straddle the plane.
  Valid in both 2D and 3D.  To clip to a bounding region *B* use
  ``A - (A - B)``.

STL ``stl('name')``
  An STL region.  Note that the region *name* must have been already
  added to the mesh file with ``pyfr region add``.  Only valid in 3D.
  Additionally, region itself *must* be closed.

Boundary ``bc/name``
  The elements adjacent to the boundary *name*.  The name may also be a
  brace enumeration ``bc/{le, te, ps, ss}``, which combines the
  elements of every named boundary.

All region also support rotation.  In 2D this is accomplished by passing
a trailing `rot=angle` argument where `angle` is a rotation angle in
degrees; for example ``box((-5, 2), (2, 0), rot=30)``.  In 3D the syntax
is `rot=(phi, theta, psi)` and corresponds to a sequence of Euler angles
in the so-called *ZYX convention*.  Region expressions can also be added
and subtracted together  arbitrarily.  For example ``box((-10, -10,
-10), (10, 10, 10)) - sphere((0, 0, 0), 3)`` will result in a
cube-shaped region with a sphere cut out of the middle.

Additional Information
----------------------

The :ref:`INI<configuration-file>` file format is very versatile. A
feature that can be useful in defining initial conditions is the
substitution feature and this is demonstrated in the
:ref:`soln-plugin-integrate` plugin example.

To prevent situations where you have solutions files for unknown
configurations, the contents of the ``.ini`` file are added as an
attribute to ``.pyfrs`` files. These files use the HDF5 format and can
be straightforwardly probed with tools such as h5dump.

In several places within the ``.ini`` file expressions may be used. As
well as the constant ``pi``, expressions containing the following
functions are supported:

#. ``+, -, *, /`` --- basic arithmetic

#. ``sin, cos, tan`` --- basic trigonometric functions (radians)

#. ``asin, acos, atan, atan2`` --- inverse trigonometric functions

#. ``exp, log`` --- exponential and the natural logarithm

#. ``tanh`` --- hyperbolic tangent

#. ``pow`` --- power, note ``**`` is not supported

#. ``sqrt`` --- square root

#. ``abs`` --- absolute value

#. ``min, max`` --- two variable minimum and maximum functions,
   arguments can be arrays
