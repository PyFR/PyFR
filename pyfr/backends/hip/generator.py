from pyfr.backends.base.generator import (BaseCodeGenerator,
                                          BaseGPUKernelGenerator)


class HIPCodeGenerator(BaseCodeGenerator):
    region_markers = {
        'fp-precise': '_Pragma("clang fp reassociate(off) contract(off)")',
        'unroll': '#pragma unroll {0}', 'simd': ''
    }
    intrinsics = {'sync': '__syncthreads()',
                  'sync_gmem': 'PYFR_SYNC_GMEM_THREADS()'}


class HIPKernelGenerator(BaseGPUKernelGenerator):
    block1d = (64, 1, 1)
    block2d = (64, 4, 1)
    codegen_cls = HIPCodeGenerator

    _lid = ('threadIdx.x', 'threadIdx.y')
    _gid = 'PYFR_GLOBAL_ID_X'
    _grp = 'ixdtype_t(PYFR_BLOCK_ID)'
    _shared_prfx = '__shared__'
    _function_qual = '__device__ '
    _ptr_arg = '{c}{t}* __restrict__ {n}'

    def _group_index(self, lsz):
        if lsz % self.backend.subgrpsz == 0:
            return f'(int) __builtin_amdgcn_readfirstlane(_bl / {lsz})'
        else:
            return super()._group_index(lsz)

    def _render_spec(self):
        kargs = [self._karg(*a) for a in self._kargs()]

        # Determine the launch bounds for the kernel
        kattrs = f'__global__ {self._launch_bounds}'

        return '{0} void {1}({2})'.format(kattrs, self.name, ', '.join(kargs))
