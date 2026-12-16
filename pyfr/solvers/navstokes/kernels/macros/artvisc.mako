<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

<%pyfr:macro name='artificial_viscosity_add' params='uin, grad_uin, fout, artvisc'>
% if shock_capturing == 'artificial-viscosity':
    fpdtype_t rcprho = 1.0/uin[0];
    fpdtype_t ke = 0.5*rcprho*rcprho*${pyfr.dot('uin[{i}]', i=(1, ndims + 1))};

    // Compute the pressure gradient
    fpdtype_t gradp[${ndims}];
% for i in range(ndims):
    gradp[${i}] = ${c['gamma'] - 1}*(grad_uin[${i}][${nvars - 1}] + ke*grad_uin[${i}][0]
                - rcprho*${pyfr.dot('uin[{j}]', f'grad_uin[{i}][{{j}}]', j=(1, ndims + 1))});
% endfor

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
