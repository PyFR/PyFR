********************
[solver-plugin-nirf]
********************

Solves the flow in a non-inertial reference frame attached to a moving
body, whose motion is either prescribed or free to respond to the force
and moment on a boundary.  Boundary and initial conditions are given in
the lab frame, other than wall velocities which are relative to the
body.  See :doc:`postproc-plugins` for exporting the solution in the
lab frame.  Parameterised with

#. ``motion`` --- how the frame moves:

    ``prescribed`` | ``free``

#. ``centre-of-rot`` --- centre of rotation and moment reference point
   (defaults to the origin):

    ``(x, y, [z])``

#. ``publish-as`` --- expose the frame state under a name for use by
   triggers (defaults to ``nirf``):

    *string*

    Published fields: ``rot_z``, ``omega_z``, ``omega_dot_z`` (rotation
    angle, angular velocity and acceleration), ``loc_x``, ``velo_x``,
    ``accel_x`` (frame position, velocity and acceleration) and their
    other components.

Prescribed motion
=================

Each is an expression in ``t``, with angles in radians.  Piecewise
expressions built from ``min`` and ``max`` should have continuous first
derivatives.

#. ``frame-loc-{x,y,[z]}`` --- frame position:

    *string*

#. ``frame-rot-{x,y,z}`` --- rotation angles of the ZYX Euler sequence,
   of which only ``frame-rot-z`` is read in 2D:

    *string*

Free motion
===========

The body responds to the force and moment on ``boundary``, with
``centre-of-rot`` taken as its centre of mass.

#. ``mass`` --- body mass:

    *float*

#. ``inertia`` --- moment of inertia about *z* (2D) or the inertia
   tensor as a flat nine-element tuple (3D):

    *float* | ``(Ixx, Ixy, Ixz, Iyx, Iyy, Iyz, Izx, Izy, Izz)``

#. ``dof`` --- comma-separated free degrees of freedom from ``x, y, rz``
   (2D) or ``x, y, z, rx, ry, rz`` (3D), or ``none`` (defaults to all):

    *string*

#. ``rtol`` --- relative tolerance on the error in the state of the
   body between its updates from the forces (defaults to zero, which
   updates every step):

    *float*

#. ``atol`` --- absolute tolerance on the same (defaults to zero):

    *float*

#. ``frame-loc0`` --- initial frame position:

    ``(x, y, [z])``

#. ``frame-velo0`` --- initial translational velocity:

    ``(u, v, [w])``

#. ``frame-rot0-euler`` --- initial rotation angle (2D) or ZYX Euler
   angles (3D), in radians:

    *float* | ``(rx, ry, rz)``

#. ``frame-rot0-quat`` --- initial orientation as a quaternion, in
   place of ``frame-rot0-euler``:

    ``(w, x, y, z)``

#. ``frame-omega0`` --- initial angular velocity about *z* (2D) or
   vector (3D):

    *float* | ``(wx, wy, wz)``

Force and trajectory output
===========================

Writes the frame state and the force and moment on ``boundary``, in
body axes, to a file.  Free motion requires ``boundary``; prescribed
motion needs it only for this output.

#. ``boundary`` --- boundary, or brace enumeration of boundaries such
   as ``{wall, fin}``, over which the pressure and viscous stress are
   integrated:

    *string*

#. ``nsteps-out`` --- write every ``nsteps-out`` steps (defaults to 1):

    *int*

#. ``dt-out`` --- write every ``dt-out`` time units, in place of
   ``nsteps-out``:

    *float*

#. ``file`` --- output file path; should the file already exist it
   will be appended to:

    *string*

#. ``file-format`` --- output file type (defaults to CSV):

    ``csv`` | ``hdf5``

#. ``header`` --- for CSV output if to write a header row or not:

    *boolean*

#. ``file-dataset`` --- for HDF5 output where in the HDF5 to write the
   data:

    *string*

#. ``file-reset`` --- if to clear any existing output when starting a
   new simulation; restarts always append:

    *boolean*

#. ``quad-deg-{etype}`` --- degree of quadrature rule for the force
   integration, optionally this can be specified for different element
   types (defaults to the solution order):

    *int*

#. ``quad-pts-{etype}`` --- name of quadrature rule (optional):

    *string*

Example:

.. code-block:: ini

    [solver-plugin-nirf]
    motion = free
    centre-of-rot = (0.0, 0.0)
    mass = 1.0
    inertia = 0.1
    dof = y, rz
    boundary = {wall, fin}
    rtol = 1e-6
    atol = 1e-8
    file = trajectory.csv
    dt-out = 1e-3
