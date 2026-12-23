<%inherit file='base'/>
<%namespace module='pyfr.backends.base.makoutil' name='pyfr'/>
<%include file='pyfr.solvers.euler.kernels.macros.entropy'/>

<%pyfr:kernel name='entropycheck' ndim='1'
              u='in fpdtype_t[${str(nupts)}][${str(nvars)}]'
              uf='in fpdtype_t[${str(nfpts)}][${str(nvars)}]'
              entmin_int='inout fpdtype_t[${str(nfaces)}]'
              ef_filter='out fpdtype_t[1]'
              filt_list='out list ixdtype_t'
              update='scalar ixdtype_t'>
    fpdtype_t dmin, pmin, emin;

    // Compute minimum entropy from current and adjacent elements
    fpdtype_t entmin = ${fpdtype_max};
% for fidx in range(nfaces):
    entmin = fmin(entmin, entmin_int[${fidx}]);
% endfor

    // Check if solution is within bounds
    ${pyfr.expand('scan_minima', 'u', 'uf', 'dmin', 'pmin', 'emin', start='0', step='1')};

    // Check if the element needs filtering
    fpdtype_uint_t oob = dmin <= 0 || pmin <= 0 || emin < entmin*${1 - e_tol};

    // Add the element to the list if it needs filtering
    @append_idx_if(filt_list, oob);

    // Hold the bound of an element to be filtered, else record its minimum
    if (update)
    {
    % for fidx in range(nfaces):
        entmin_int[${fidx}] = oob ? entmin : emin;
    % endfor
    }

    ef_filter[0] = 1.0;
</%pyfr:kernel>
