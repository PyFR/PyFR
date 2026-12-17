<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

<%pyfr:macro name='artificial_viscosity_add' params='uin, grad_uin, fout, artvisc'>
% if shock_capturing == 'artificial-viscosity':
    // Compute the pressure gradient
    fpdtype_t gradp[${ndims}];
    ${pyfr.expand('grad_state', 'uin', 'grad_uin', p='gradp')};

    // Density and momentum fluxes
% for i, j in pyfr.ndrange(ndims, nvars - 1):
    fout[${i}][${j}] -= artvisc*grad_uin[${i}][${j}];
% endfor

    // Energy flux, diffusing E + p
% for i in range(ndims):
    fout[${i}][${nvars - 1}] -= artvisc*(grad_uin[${i}][${nvars - 1}] + gradp[${i}]);
% endfor
% endif
</%pyfr:macro>
