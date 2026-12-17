from pyfr.exprs import let


class Transport:
    # Pass the viscosity as a kernel argument
    externs = ['mu']

    def __init__(self, cfg, eos, externs={}):
        self.c = cfg.items_as('constants', float) | externs
        self.eos = eos

        # Select the viscosity law
        visc_corr = cfg.get('solver', 'viscosity-correction', 'none')
        if visc_corr == 'sutherland':
            self.viscosity = self._sutherland
        elif visc_corr == 'power-law':
            self.viscosity = self._power_law
        elif visc_corr == 'none':
            self.viscosity = self._constant
        else:
            raise ValueError('Invalid viscosity-correction option')

    def conductivity(self, pris):
        # Relate the heat flux to the gradient of cp*T by the Prandtl number
        return 1/self.c['Pr']*self.viscosity(pris)

    def _constant(self, pris):
        return self.c['mu']

    def _sutherland(self, pris):
        mu, cpTref, cpTs = self.c['mu'], self.c['cpTref'], self.c['cpTs']

        cpT = let('cpT', self.eos.cpT(pris))
        Trat = let('Trat', 1/cpTref*cpT)

        return mu*(cpTref + cpTs)*Trat**1.5/(cpT + cpTs)

    def _power_law(self, pris):
        Trat = 1/self.c['cpTref']*self.eos.cpT(pris)

        return self.c['mu']*Trat**self.c['visc-exp']
