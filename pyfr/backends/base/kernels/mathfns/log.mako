${qual}static inline fpdtype_t ${cname}(fpdtype_t x)
{
    // Increment the exponent of x if its mantissa exceeds sqrt(2)
    union { fpdtype_t f; fpdtype_uint_t u; } _b, _e;
    _b.f = x;
    _b.u += ${hex(sqrt2_carry)};

    // Split x into its exponent e and a mantissa m in (sqrt(1/2), sqrt(2)]
    _e.u = ((_b.u >> ${eshift}) & ${hex(emask)}) | ${hex(int_bits)};
    _b.u = (_b.u & ${hex(mmask)}) + ${hex(sqrt2_base)};

    // Convert e to floating point and fence it from reassociation
    _e.f -= ${int_bias}${fsuffix};
    _e.u &= ~(fpdtype_uint_t) 0xff;
    fpdtype_t m = _b.f, e = _e.f;

    // Approximate log(m) = f - s*(f - r) using the series for 2*atanh(s)
    fpdtype_t f = m - 1, s = f / (2 + f), w = s*s;
    fpdtype_t r = w*(${poly});
    fpdtype_t lm = f - s*(f - r);
% if lbe != 1:

    // Convert log(m) into our base
    lm *= ${lbe}${fsuffix};
% endif

    // Add in e*log(2) to obtain log(x)
% if lb2lo:
    return fma(e, ${lb2hi}${fsuffix}, fma(e, ${lb2lo}${fsuffix}, lm));
% else:
    return fma(e, ${lb2hi}${fsuffix}, lm);
% endif
}
