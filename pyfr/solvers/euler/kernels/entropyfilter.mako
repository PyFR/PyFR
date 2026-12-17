<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>
<%include file='pyfr.solvers.euler.kernels.macros.entropy'/>

<%
    # Bounds which the limiter restores in turn
    limits = [('d', f'{eps}*davg'), ('p', f'{eps}*pavg'), ('e', 'entmin')]
%>

<%pyfr:macro name='get_minima' params='u, uf, dmin, pmin, emin'>
    fpdtype_t d, p, e;
    fpdtype_t ui[${nvars}];

    dmin = ${fpdtype_max}; pmin = ${fpdtype_max}; emin = ${fpdtype_max};

    for (int i = 0; i < ${nupts}; i++)
    {
    % for j in range(nvars):
        ui[${j}] = u[i][${j}];
    % endfor

        ${pyfr.expand('compute_entropy', 'ui', 'd', 'p', 'e')};
        dmin = fmin(dmin, d); pmin = fmin(pmin, p); emin = fmin(emin, e);
    }

    % if not fpts_in_upts:
    for (int fidx = 0; fidx < ${nfpts}; fidx++)
    {
        % for vidx in range(nvars):
        ui[${vidx}] = uf[fidx][${vidx}];
        % endfor

        ${pyfr.expand('compute_entropy', 'ui', 'd', 'p', 'e')};
        dmin = fmin(dmin, d); pmin = fmin(pmin, p); emin = fmin(emin, e);
    }
    % endif
</%pyfr:macro>

<%pyfr:macro name='apply_filter_full' params='umodes, vdm, uf, f'>
    // Precompute filter factors per basis degree
    fpdtype_t ffac[${order + 1}];
    fpdtype_t v = ffac[0] = 1.0;

    // Utilize exp(-zeta*(p+1)**2) = exp(-zeta*p**2)*exp(-2*zeta*p)*exp(-zeta)
% for d in range(1, order + 1):
    ffac[${d}] = ffac[${d - 1}]*v*v*f;
    v *= f;
% endfor

    // Compute filtered solution
    for (int uidx = 0; uidx < ${nupts}; uidx++)
    {
        for (int vidx = 0; vidx < ${nvars}; vidx++)
        {
            fpdtype_t tmp = 0.0;

            // Group terms by basis order
        % for d in range(order + 1):
            tmp += ffac[${d}]*(${' + '.join(f'vdm[uidx][{k}]*umodes[{k}][vidx]'
                                              for k, dd in enumerate(ubdegs) if dd == d)});
        % endfor

            uf[uidx][vidx] = tmp;
        }
    }
</%pyfr:macro>

<%pyfr:macro name='apply_filter_single' params='up, f, entmin, dlim, plim, h'>
    // Start accumulation
    fpdtype_t ui[${nvars}];
% for vidx in range(nvars):
    ui[${vidx}] = up[0][${vidx}];
% endfor

    // Apply filter to local value
    fpdtype_t v = 1.0, v2 = 1.0;
    for (int pidx = 1; pidx < ${order+1}; pidx++)
    {
        // Utilize exp(-zeta*(p+1)**2) = exp(-zeta*p**2)*exp(-2*zeta*p)*exp(-zeta)
        v2 *= v*v*f;
        v *= f;

        % for vidx in range(nvars):
        ui[${vidx}] += v2*up[pidx][${vidx}];
        % endfor
    }

    // Compute the margin to the bounds, positive when the state meets them
    fpdtype_t d, p, dg;
    ${pyfr.expand('entropy', 'ui', d='d', pth='p')};
    ${pyfr.expand('pth_rs', 'fabs(ui[0])', 'fmax(entmin, 0.0)', pth='dg')};
    h = (d > dlim) ? p - plim - dg : -fabs(p) - plim - dg;
</%pyfr:macro>

<%pyfr:kernel name='entropyfilter' ndim='1'
              u='inout fpdtype_t[${str(nupts)}][${str(nvars)}]'
              uf='inout fpdtype_t[${str(nfpts)}][${str(nvars)}]'
              entmin_int='inout fpdtype_t[${str(nfaces)}]'
              ef_filter='out fpdtype_t[1]'
              vdm='in broadcast fpdtype_t[${str(nefpts)}][${str(nupts)}]'
              invvdm='in broadcast fpdtype_t[${str(nupts)}][${str(nupts)}]'
              m0='in broadcast fpdtype_t[${str(nfpts)}][${str(nupts)}]'
              mean_wts='in fpdtype_t[${str(nupts)}]'
              update='scalar ixdtype_t'>
    fpdtype_t dmin, pmin, emin;
    fpdtype_t f = 1.0;

    // Compute minimum entropy from current and adjacent elements
    fpdtype_t entmin = ${fpdtype_max};
    for (int fidx = 0; fidx < ${nfaces}; fidx++) entmin = fmin(entmin, entmin_int[fidx]);

    // Check if solution is within bounds
    ${pyfr.expand('get_minima', 'u', 'uf', 'dmin', 'pmin', 'emin')};

    // Compute mean quantities using per-element weights
    fpdtype_t uavg[${nvars}];
    % for vidx in range(nvars):
    uavg[${vidx}] = ${pyfr.dot('mean_wts[{k}]', f'u[{{k}}][{vidx}]', k=nupts)};
    % endfor

    // Relax the entropy bound to one the fully filtered element can meet
    fpdtype_t davg, pavg, eavg;
    ${pyfr.expand('compute_entropy', 'uavg', 'davg', 'pavg', 'eavg')};
    entmin = fmin(entmin, eavg);

    // Check if the element needs filtering
    int oob = dmin <= 0 || pmin <= 0 || emin < entmin*${1 - e_tol};

    // Filter if out of bounds
    % if not linearise:
    if (oob)
    {
        // Compute modal basis
        fpdtype_t umodes[${nupts}][${nvars}];
        for (int uidx = 0; uidx < ${nupts}; uidx++)
        {
            for (int vidx = 0; vidx < ${nvars}; vidx++)
            {
                umodes[uidx][vidx] = ${pyfr.dot('invvdm[uidx][{k}]', 'u[{k}][vidx]', k=nupts)};
            }
        }

        // Setup filter (solve for f = exp(-zeta))
        fpdtype_t f_low, f_high, fnew;

        fpdtype_t h, h_low, h_high;

        // Set the floors which the filtered density and pressure must exceed
        fpdtype_t dlim = ${eps}*davg, plim = ${eps}*pavg;

        // Compute f on a rolling basis per solution point
        fpdtype_t up[${order+1}][${nvars}];

        for (int uidx = 0; uidx < ${nefpts}; uidx++)
        {
            // Group nodal contributions by common filter factor
            % for pidx, vidx in pyfr.ndrange(order+1, nvars):
            up[${pidx}][${vidx}] = (${' + '.join(f'vdm[uidx][{k}]*umodes[{k}][{vidx}]'
                                                   for k, dd in enumerate(ubdegs) if dd == pidx)});
            % endfor

            // Compute constraints with current minimum f value
            ${pyfr.expand('apply_filter_single', 'up', 'f', 'entmin',
                          'dlim', 'plim', 'h_high')};

            // Update f if constraints aren't satisfied
            if (h_high < 0)
            {
                // Set root-finding interval
                f_high = 1.0;
                f_low = 0.0;

                // Compute constraints with the unfiltered point
                ${pyfr.expand('apply_filter_single', 'up', 'f_high', 'entmin',
                              'dlim', 'plim', 'h_high')};
                h_low = 0;
                int side = 0;

                // Ask for no filtering if the unfiltered point is within bounds
                f_low = (h_high >= 0) ? f_high : f_low;

                // Find the largest bounds-preserving f with Illinois algorithm
                for (int iter = 0; iter < ${niters} && h_high < 0; iter++)
                {
                    // Bisect until bracketed, then use false position
                    fnew = (h_low > 0) ? (f_low*h_high - f_high*h_low)/(h_high - h_low) : 0.5*(f_low + f_high);

                    // Compute filtered state
                    ${pyfr.expand('apply_filter_single', 'up', 'fnew',
                                  'entmin', 'dlim', 'plim', 'h')};

                    // Update brackets
                    if (h >= 0)
                    {
                        h_high = (side == 1) ? 0.5*h_high : h_high;
                        f_low = fnew;
                        h_low = h;
                        side = 1;
                    }
                    else
                    {
                        h_low = (side == 2) ? 0.5*h_low : h_low;
                        f_high = fnew;
                        h_high = h;
                        side = 2;
                    }
                }

                // Set current minimum f as the bounds-preserving value
                f = fmin(f, f_low);
            }
        }

        // Filter full solution with bounds-preserving f value
        ${pyfr.expand('apply_filter_full', 'umodes', 'vdm', 'u', 'f')};

        // Account for mass defect in reference-space filtering
        fpdtype_t duavg[${nvars}] = {0};
        % for vidx in range(nvars):
        duavg[${vidx}] = uavg[${vidx}] - ${pyfr.dot('mean_wts[{k}]', f'u[{{k}}][{vidx}]', k=nupts)};
        % endfor

        %for uidx, vidx in pyfr.ndrange(nupts, nvars):
        u[${uidx}][${vidx}] += duavg[${vidx}];
        % endfor

        // Interpolate the filtered solution to the flux points
        % if fpts_in_upts:
        % for fidx, vidx in pyfr.ndrange(nfpts, nvars):
        uf[${fidx}][${vidx}] = u[${fpts_map[fidx]}][${vidx}];
        % endfor
        % else:
        for (int fidx = 0; fidx < ${nfpts}; fidx++)
        {
            for (int vidx = 0; vidx < ${nvars}; vidx++)
            {
                uf[fidx][vidx] = ${pyfr.dot('m0[fidx][{k}]', 'u[{k}][vidx]',
                                            k=nupts)};
            }
        }
        % endif

        // Calculate minimum entropy from filtered solution
        ${pyfr.expand('get_minima', 'u', 'uf', 'dmin', 'pmin', 'emin')};
    }
    % endif

    // Apply linearised limiting
    if (dmin <= 0 || pmin <= 0 || emin < entmin*${1 - e_tol})
    {
        // Apply density, pressure, and entropy limiting sequentially
        fpdtype_t alpha;
        % for fvar, bound in limits:
        if (${fvar}min < ${bound})
        {
            alpha = (${fvar}min - (${bound}))/(${fvar}min - ${fvar}avg);
            alpha = fmin(fmax(alpha, 0.0), 1.0);
            f = fmin(f, 1.0 - alpha);

            % for uidx, vidx in pyfr.ndrange(nupts, 1 if fvar == 'd' else nvars):
            u[${uidx}][${vidx}] += alpha*(uavg[${vidx}] - u[${uidx}][${vidx}]);
            % endfor

            for (int fidx = 0; fidx < ${nfpts}; fidx++)
            {
            % for vidx in range(1 if fvar == 'd' else nvars):
                uf[fidx][${vidx}] += alpha*(uavg[${vidx}] - uf[fidx][${vidx}]);
            % endfor
            }

            ${pyfr.expand('get_minima', 'u', 'uf', 'dmin', 'pmin', 'emin')};
        }
        % endfor
    }

    // Set new minimum entropy within element for next stage
    if (update)
    {
        // Hand on the entropy of the mean when filtered with no bound
        fpdtype_t ehold = (entmin > ${-fpdtype_max}) ? entmin : eavg;

% for fidx in range(nfaces):
        entmin_int[${fidx}] = oob ? fmax(emin, ehold) : emin;
% endfor
    }

    // Output the filter strength
    ef_filter[0] = f;
</%pyfr:kernel>
