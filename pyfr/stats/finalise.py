import numpy as np

from pyfr.exprs import ExprEvaluator


class AlgebraicEvaluator(ExprEvaluator):
    def __init__(self, derived, hidden={}, compound=()):
        self._labels = list(derived)

        # Hidden quantities join the evaluation namespace
        super().__init__(self._labels, hidden | derived, compound)

    def __call__(self, fields):
        # Ratios are NaN where the statistics vanish
        with np.errstate(divide='ignore', invalid='ignore'):
            return dict(zip(self._labels, super().__call__(fields)))
