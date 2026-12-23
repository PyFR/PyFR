<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

<%pyfr:macro name='compute_entropy' params='cons, rho, p, e'>
    // Compute the pressure
    fpdtype_t s;
    ${pyfr.expand('entropy', 'cons', d='rho', pth='p', s='s')};

    // Compute entropy
    e = (rho > 0 && p > 0) ? s : ${fpdtype_max};
</%pyfr:macro>

<%pyfr:macro name='scan_minima' params='u, uf, dmin, pmin, emin, start, step'>
<% pts = [('u', nupts)] if fpts_in_upts else [('u', nupts), ('uf', nfpts)] %>
    // Compute minimum entropy across element
    fpdtype_t d, p, e;
    fpdtype_t ui[${nvars}];

    dmin = ${fpdtype_max}; pmin = ${fpdtype_max}; emin = ${fpdtype_max};

% for v, npts in pts:
    for (int i = start; i < ${npts}; i += step)
    {
    % for j in range(nvars):
        ui[${j}] = ${v}[i][${j}];
    % endfor

        ${pyfr.expand('compute_entropy', 'ui', 'd', 'p', 'e')};
        dmin = fmin(dmin, d); pmin = fmin(pmin, p); emin = fmin(emin, e);
    }
% endfor
</%pyfr:macro>

<%pyfr:macro name='get_minima' params='u, uf, dmin, pmin, emin'>
    ${pyfr.expand('scan_minima', 'u', 'uf', 'dmin', 'pmin', 'emin',
                  start='@lidx', step='@lsz')};

    // Combine the minima found by the lanes
    #pragma pyfr allreduce(dmin, pmin, emin)
    {
        dmin = fmin(dmin, @partner(dmin));
        pmin = fmin(pmin, @partner(pmin));
        emin = fmin(emin, @partner(emin));
    }
</%pyfr:macro>
