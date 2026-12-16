<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>
<%include file='pyfr.solvers.euler.kernels.macros.eos'/>

<%
rho_wt, rho_se_off, ducros_reg = 0.5, 0.5, 0.05
se0 = math.log10(s0/order**4)
nspc = nupts**(1/ndims) - 1
curl = [(a, m) for a in range(ndims) for m in range(a)]
%>

<%pyfr:kernel name='shocksensor' ndim='1'
              sm='in fpdtype_t[${str(nupts)}][2]'
              u='in fpdtype_t[${str(nupts)}][${str(nvars)}]'
              mean_wts='in fpdtype_t[${str(nupts)}]'
              gop='in broadcast fpdtype_t[${str(nupts)}][${str(ndims)}]'
              hjinv='in fpdtype_t[${str(ndims)}][${str(ndims)}]'
              h='in fpdtype_t[1]'
              artvisc_vtx='inout view(${str(nverts)}) reduce(max) fpdtype_t'>
    fpdtype_t mu = 0.0;

    // Sum the modal energies of the pressure and the density
    fpdtype_t totEn_p = ${fpdtype_min}, pnEn_p = ${fpdtype_min};
    fpdtype_t totEn_rho = ${fpdtype_min}, pnEn_rho = ${fpdtype_min};
% for m, bmode in enumerate(ind_modes):
    totEn_p += sm[${m}][0]*sm[${m}][0];
    totEn_rho += sm[${m}][1]*sm[${m}][1];
% if bmode:
    pnEn_p += sm[${m}][0]*sm[${m}][0];
    pnEn_rho += sm[${m}][1]*sm[${m}][1];
% endif
% endfor

    // Smoothness indicator
    fpdtype_t se_p = ${1/math.log(10)}*log(pnEn_p/totEn_p) - ${se0};
    fpdtype_t se_rho = ${1/math.log(10)}*log(pnEn_rho/totEn_rho) - ${se0 + rho_se_off};

    // Compute cell-wise artificial viscosity
    fpdtype_t mu_p = (se_p <= ${-kappa}) ? 0.0 : 0.5*(1.0 + sin(${0.5*math.pi/kappa}*fmin(se_p, ${kappa})));
    fpdtype_t mu_rho = (se_rho <= ${-kappa}) ? 0.0 : 0.5*(1.0 + sin(${0.5*math.pi/kappa}*fmin(se_rho, ${kappa})));

    // Form the viscosity where either sensor has fired
    if (mu_p > 0.0 || mu_rho > 0.0)
    {
        // Compute the mean state
        fpdtype_t ub[${nvars}] = {};
        for (int i = 0; i < ${nupts}; i++)
        {
% for j in range(nvars):
            ub[${j}] += mean_wts[i]*u[i][${j}];
% endfor
        }

        // Compute the sound speed and squared momentum of the mean state
        fpdtype_t pbar, invrhobar = 1.0/fmax(ub[0], 1e-10);
        ${pyfr.expand('compute_pressure', 'ub', 'pbar')};
        fpdtype_t csnd = sqrt(${c['gamma']}*fmax(pbar, 1e-10)*invrhobar);
        fpdtype_t msq = ${pyfr.dot('ub[{k}]', k=(1, ndims + 1))};

        // Compute the mean gradient of the velocity scaled by the element length
        fpdtype_t gr[${ndims}][${ndims}] = {{0}};
        for (int i = 0; i < ${nupts}; i++)
        {
            fpdtype_t invrho = 1.0/fmax(u[i][0], 1e-10);
% for a, k in pyfr.ndrange(ndims, ndims):
            gr[${a}][${k}] += gop[i][${k}]*(invrho*u[i][${a + 1}]);
% endfor
        }
        fpdtype_t gv[][${ndims}] = ${pyfr.array(pyfr.dot('hjinv[{k}][{{m}}]', 'gr[{{a}}][{k}]', k=ndims), a=ndims, m=ndims)};

        // Scale by the share of compression in the velocity gradient
        fpdtype_t om[] = ${pyfr.carray(f'gv[{a}][{m}] - gv[{m}][{a}]' for a, m in curl)};
        fpdtype_t dneg = fmin(${' + '.join(f'gv[{k}][{k}]' for k in range(ndims))}, 0.0);
        fpdtype_t d2 = dneg*dneg, w2 = ${pyfr.dot('om[{k}]', k=len(curl))};
        mu_p *= d2/(d2 + w2 + ${ducros_reg**2}*csnd*csnd);

        // Scale by the wave speed and the length of the element
        mu = ${max_artvisc/nspc**2}*h[0]*fmax(mu_p, ${rho_wt}*mu_rho)*(invrhobar*sqrt(msq) + csnd);
    }

% for i in range(nverts):
    artvisc_vtx[${i}] = mu;
% endfor
</%pyfr:kernel>
