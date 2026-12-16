<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>
<%include file='pyfr.solvers.euler.kernels.macros.eos'/>

<%pyfr:kernel name='shockvars' ndim='2'
              u='in fpdtype_t[${str(nvars)}]'
              s='out fpdtype_t[2]'>
    fpdtype_t p;
    ${pyfr.expand('compute_pressure', 'u', 'p')};
    s[0] = p;
    s[1] = u[0];
</%pyfr:kernel>
