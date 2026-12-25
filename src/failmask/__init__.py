"""failmask: failure-aware evaluation of soil-water reconstruction in sensor networks."""
__version__ = "0.2.0"

from .api import optimism_gap, realistic_masks  # noqa: F401
from .caf import Cube, load_caf  # noqa: F401
from .failmodel import FailureModel  # noqa: F401
from .ismn_net import load_ismn_network  # noqa: F401
