import numpy as np

from pyfr.exprs import let


class IdealGas:
    name = 'ideal'

    # Bake every constant into the kernels
    externs = []

    def __init__(self, c):
        self.gamma = c['gamma']

    def pressure(self, cons):
        rho, *rhovs, E = cons
        invrho = let('invrho', 1/rho)

        return (self.gamma - 1)*(E - 0.5*invrho*sum(rv*rv for rv in rhovs))

    def bulk_modulus(self, pris):
        return self.gamma*pris[-1]

    def gruneisen(self, pris):
        return self.gamma - 1

    def sound_speed(self, pris):
        return np.sqrt(self.bulk_modulus(pris)/pris[0])

    def positives(self, pris):
        return [pris[0], pris[-1]]

    def entropy(self, pris):
        invrho = let('invrho', 1/pris[0])

        return pris[-1]*invrho**self.gamma

    def pressure_rs(self, rho, s):
        return s*rho**self.gamma

    def rhoe_rp(self, rho, p):
        return 1/(self.gamma - 1)*p

    def energy(self, pris):
        rho, p = pris[0], pris[-1]

        return self.rhoe_rp(rho, p)/rho

    def cpT_re(self, rho, e):
        return self.gamma*e

    def cpT(self, pris):
        return self.cpT_re(pris[0], self.energy(pris))

    def pressure_rT(self, rho, cpT):
        return (self.gamma - 1)/self.gamma*cpT*rho

    def mach(self, pris):
        rho, *vs, p = pris

        return np.sqrt(sum(v*v for v in vs)*rho/self.bulk_modulus(pris))

    def p0(self, pris):
        gamma, mach = self.gamma, let('mach', self.mach(pris))

        return pris[-1]*(1 + 0.5*(gamma - 1)*mach*mach)**(gamma/(gamma - 1))

    def cpT0(self, pris):
        rho, *vs, p = pris

        return self.cpT(pris) + 0.5*sum(v*v for v in vs)

    def pri_to_con(self, pris):
        rho, *vs, p = pris

        # Multiply velocity components by rho
        rhovs = [rho*v for v in vs]

        # Compute the energy
        E = self.rhoe_rp(rho, p) + 0.5*rho*sum(v*v for v in vs)

        return [rho, *rhovs, E]

    def con_to_pri(self, cons):
        rho, *rhovs, E = cons
        invrho = let('invrho', 1/rho)

        # Divide momentum components by rho
        vs = [invrho*rhov for rhov in rhovs]

        # Compute the pressure
        p = let('p', self.pressure(cons))

        return [rho, *vs, p]

    def con_is_admissible(self, cons):
        rho, E = cons[0], cons[-1]

        # Given a positive density p > 0 reduces to 2*rho*E > |rho*u|^2
        msq = sum(rhov*rhov for rhov in cons[1:-1])

        return (rho > 0) & (2*rho*E > msq)
