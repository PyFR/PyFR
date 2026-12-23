<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>
<%include file='pyfr.solvers.euler.kernels.macros.entropy'/>

<%
    # Bounds which the limiter restores in turn
    limits = [('d', f'{eps}*davg'), ('p', f'{eps}*pavg'), ('e', 'entmin')]
%>

<%pyfr:macro name='get_mean' params='u, mean_wts, uavg'>
    for (int vidx = @lidx; vidx < ${nvars}; vidx += @lsz)
    {
        fpdtype_t tmp = 0.0;

        for (int k = 0; k < ${nupts}; k++)
            tmp += mean_wts[k]*u[k][vidx];

        uavg[vidx] = tmp;
    }
</%pyfr:macro>

<%pyfr:macro name='transform' params='mat, u'>
    // Stage the rows a lane computes until every lane has read its input
    fpdtype_t ul[(${nupts} + @lsz - 1) / @lsz][${nvars}];

    for (int uidx = @lidx; uidx < ${nupts}; uidx += @lsz)
    {
        fpdtype_t ui[${nvars}] = @dot(mat[uidx], u);

    % for vidx in range(nvars):
        ul[uidx / @lsz][${vidx}] = ui[${vidx}];
    % endfor
    }
    @sync();

    for (int uidx = @lidx; uidx < ${nupts}; uidx += @lsz)
    {
    % for vidx in range(nvars):
        u[uidx][${vidx}] = ul[uidx / @lsz][${vidx}];
    % endfor
    }
    @sync();
</%pyfr:macro>

<%pyfr:macro name='apply_filter_full' params='umodes, vdm, f'>
<% kdeg = ' + '.join(f'(k >= {o})' for o in degoffs[1:-1]) %>
    // Precompute filter factors per basis degree
    fpdtype_t ffac[${order + 1}];
    fpdtype_t v = ffac[0] = 1.0;

    // Utilize exp(-zeta*(p+1)**2) = exp(-zeta*p**2)*exp(-2*zeta*p)*exp(-zeta)
% for d in range(1, order + 1):
    ffac[${d}] = ffac[${d - 1}]*v*v*f;
    v *= f;
% endfor

    // Group terms by basis order
    for (int k = @lidx; k < ${nupts}; k += @lsz)
    {
        fpdtype_t fk = ffac[${kdeg}];

    % for vidx in range(nvars):
        umodes[k][${vidx}] *= fk;
    % endfor
    }
    @sync();

    // Compute filtered solution
    ${pyfr.expand('transform', 'vdm', 'umodes')};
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
              coop='${str(nefpts)}'
              filt_list='in list ixdtype_t'
              u='inout fpdtype_t[${str(nupts)}][${str(nvars)}]'
              uf='inout fpdtype_t[${str(nfpts)}][${str(nvars)}]'
              entmin_int='inout fpdtype_t[${str(nfaces)}]'
              ef_filter='out fpdtype_t[1]'
              vdm='in broadcast fpdtype_t[${str(nefpts)}][${str(nupts)}]'
              invvdm='in broadcast fpdtype_t[${str(nupts)}][${str(nupts)}]'
              m0='in broadcast fpdtype_t[${str(nfpts)}][${str(nupts)}]'
              mean_wts='in fpdtype_t[${str(nupts)}]'
              update='scalar ixdtype_t'>
    shared s_u = @load(u);
    shared fpdtype_t s_avg[${nvars}];
    @sync();

    fpdtype_t dmin, pmin, emin;
    fpdtype_t f = 1.0;

    // Compute minimum entropy from current and adjacent elements
    fpdtype_t entmin = ${fpdtype_max};
    for (int fidx = 0; fidx < ${nfaces}; fidx++) entmin = fmin(entmin, entmin_int[fidx]);

    // Compute mean quantities using per-element weights
    ${pyfr.expand('get_mean', 's_u', 'mean_wts', 's_avg')};

  % if linearise:
    @sync();

    // Check if solution is within bounds
    ${pyfr.expand('get_minima', 's_u', 'uf', 'dmin', 'pmin', 'emin')};
  % else:
    // Note the points of each lane which violate their bounds
    fpdtype_uint_t oob[(${nefpts} + @lsz - 1) / @lsz];

    for (int uidx = @lidx; uidx < ${nefpts}; uidx += @lsz)
    {
        fpdtype_t d, p, e;
        fpdtype_t ui[${nvars}];

        if (uidx < ${nupts})
        {
        % for vidx in range(nvars):
            ui[${vidx}] = s_u[uidx][${vidx}];
        % endfor
        }
    % if not fpts_in_upts:
        else
        {
        % for vidx in range(nvars):
            ui[${vidx}] = uf[uidx - ${nupts}][${vidx}];
        % endfor
        }
    % endif

        // Check the unfiltered point against its bounds
        ${pyfr.expand('compute_entropy', 'ui', 'd', 'p', 'e')};
        oob[uidx / @lsz] = d <= 0 || p <= 0 || e < entmin;
    }

    // Compute modal basis
    ${pyfr.expand('transform', 'invvdm', 's_u')};
  % endif

    fpdtype_t uavg[${nvars}];
    % for vidx in range(nvars):
    uavg[${vidx}] = s_avg[${vidx}];
    % endfor

    // Relax the entropy bound to one the fully filtered element can meet
    fpdtype_t davg, pavg, eavg;
    ${pyfr.expand('compute_entropy', 'uavg', 'davg', 'pavg', 'eavg')};
    entmin = fmin(entmin, eavg);

    // Filter if out of bounds
    % if not linearise:
    {
        // Setup filter (solve for f = exp(-zeta))
        fpdtype_t f_low, f_high, fnew;
        fpdtype_t h, h_low, h_high;

        // Set the floors which the filtered density and pressure must exceed
        fpdtype_t dlim = ${eps}*davg, plim = ${eps}*pavg;

        // Compute f on a rolling basis per solution point
        fpdtype_t up[${order + 1}][${nvars}];

        for (int uidx = @lidx; uidx < ${nefpts}; uidx += @lsz)
        {
            // Update f if constraints aren't satisfied
            if (oob[uidx / @lsz])
            {
                // Group nodal contributions by common filter factor
                % for pidx, vidx in pyfr.ndrange(order + 1, nvars):
                up[${pidx}][${vidx}] = 0.0;
                % endfor
                % for pidx, kend in enumerate(degoffs[1:]):
                for (int k = ${degoffs[pidx]}; k < ${kend}; k++)
                {
                    fpdtype_t vk = vdm[uidx][k];

                % for vidx in range(nvars):
                    up[${pidx}][${vidx}] += vk*s_u[k][${vidx}];
                % endfor
                }
                % endfor

                // Set root-finding interval
                f_high = 1.0;
                f_low = 0.0;

                // Compute constraints with the unfiltered point
                ${pyfr.expand('apply_filter_single', 'up', 'f_high', 'entmin',
                              'dlim', 'plim', 'h_high')};
                h_low = 0;
                fpdtype_uint_t side = 0;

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

        // Take the smallest f over the points of the element
        #pragma pyfr allreduce(f)
        {
            f = fmin(f, @partner(f));
        }

        // Filter full solution with bounds-preserving f value
        ${pyfr.expand('apply_filter_full', 's_u', 'vdm', 'f')};

        // Account for mass defect in reference-space filtering
        ${pyfr.expand('get_mean', 's_u', 'mean_wts', 's_avg')};
        @sync();

        for (int uidx = @lidx; uidx < ${nupts}; uidx += @lsz)
        {
        % for vidx in range(nvars):
            s_u[uidx][${vidx}] += uavg[${vidx}] - s_avg[${vidx}];
        % endfor
        }
        @sync();

        // Interpolate the filtered solution to the flux points
        for (int fidx = @lidx; fidx < ${nfpts}; fidx += @lsz)
        {
        % if fpts_in_upts:
            const int fmap[${nfpts}] = ${pyfr.carray(fpts_map)};

        % for vidx in range(nvars):
            uf[fidx][${vidx}] = s_u[fmap[fidx]][${vidx}];
        % endfor
        % else:
            fpdtype_t ufi[${nvars}] = @dot(m0[fidx], s_u);

        % for vidx in range(nvars):
            uf[fidx][${vidx}] = ufi[${vidx}];
        % endfor
        % endif
        }

        // Calculate minimum entropy from filtered solution
        ${pyfr.expand('get_minima', 's_u', 'uf', 'dmin', 'pmin', 'emin')};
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

        % for v, npts in [('s_u', nupts), ('uf', nfpts)]:
            for (int i = @lidx; i < ${npts}; i += @lsz)
            {
            % for vidx in range(1 if fvar == 'd' else nvars):
                ${v}[i][${vidx}] += alpha*(uavg[${vidx}] - ${v}[i][${vidx}]);
            % endfor
            }
        % endfor

            ${pyfr.expand('get_minima', 's_u', 'uf', 'dmin', 'pmin', 'emin')};
        }
        % endfor
    }
    @sync();

    // Write the filtered solution back
    @store(u, s_u);

    if (@lidx == 0)
    {
        // Set new minimum entropy within element for next stage
        if (update)
        {
            // Use the entropy of the mean as the bound where none has been set
            fpdtype_t ehold = (entmin > ${-fpdtype_max}) ? entmin : eavg;

        % for fidx in range(nfaces):
            entmin_int[${fidx}] = fmax(emin, ehold);
        % endfor
        }

        // Output the filter strength
        ef_filter[0] = f;
    }
</%pyfr:kernel>
