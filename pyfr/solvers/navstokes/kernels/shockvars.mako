<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>

<%pyfr:kernel name='shockvars' ndim='2'
              u='in fpdtype_t[${str(nvars)}]'
              s='out fpdtype_t[2]'>
    fpdtype_t p;
    ${pyfr.expand('state', 'u', p='p')};
    s[0] = p;
    s[1] = u[0];
</%pyfr:kernel>
