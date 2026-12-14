"""thinsynthesis: optically thin synthesis with arbitrary response functions R(T, n_e).

from thinsynthesis import Response, synthesize
"""

from .constants import grph_from_abundances
from .opacity import Opacity, sigma_bf_cm2
from .response import Response
from .synthesis import SynthesisResult, synthesize
from .version import __version__

__all__ = [
    "Opacity",
    "Response",
    "SynthesisResult",
    "__version__",
    "grph_from_abundances",
    "sigma_bf_cm2",
    "synthesize",
]
