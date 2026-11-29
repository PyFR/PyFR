<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

<% cyc = [(1, 2), (2, 0), (0, 1)][:ndims] %>

<%pyfr:macro name='nirf_source' params='t, u, ploc, src'
             externs='frame_omega_x, frame_omega_y, frame_omega_z,
                      frame_alpha_x, frame_alpha_y, frame_alpha_z,
                      frame_ajerk_x, frame_ajerk_y, frame_ajerk_z,
                      frame_baccel_x, frame_baccel_y, frame_baccel_z,
                      frame_bjerk_x, frame_bjerk_y, frame_bjerk_z,
                      frame_tode'>
    fpdtype_t omega[] = ${pyfr.carray(frame_omega)};
    fpdtype_t alpha[] = ${pyfr.carray(frame_alpha)};
    fpdtype_t r[3] = {}, v[3] = {}, oxr[3] = {}, f[${ndims}];
    fpdtype_t invrho = 1.0/u[0];

% for i in range(ndims):
    r[${i}] = ploc[${i}] - ${frame_origin[i]};
    v[${i}] = invrho*u[${i + 1}];
% endfor

% for i, (j, k) in enumerate(cyc):
    oxr[${i}] = omega[${j}]*r[${k}] - omega[${k}]*r[${j}];
% endfor

    // Sum the centrifugal, Coriolis, Euler and linear acceleration forces
% for i, (j, k) in enumerate(cyc):
    f[${i}] = -u[0]*(omega[${j}]*oxr[${k}] - omega[${k}]*oxr[${j}]
                     + 2.0*(omega[${j}]*v[${k}] - omega[${k}]*v[${j}])
                     + alpha[${j}]*r[${k}] - alpha[${k}]*r[${j}]
                     + (${frame_baccel[i]}));
    src[${i + 1}] += f[${i}];
% endfor

    // Add the work done by these forces to the energy equation
    src[${nvars - 1}] += ${pyfr.dot('f[{i}]', 'v[{i}]', i=ndims)};
</%pyfr:macro>
