<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

<%pyfr:macro name='compute_entropy' params='cons, rho, p, e'>
    // Compute the pressure
    fpdtype_t s;
    ${pyfr.expand('entropy', 'cons', d='rho', pth='p', s='s')};

    // Compute entropy
    e = (rho > 0 && p > 0) ? s : ${fpdtype_max};
</%pyfr:macro>
