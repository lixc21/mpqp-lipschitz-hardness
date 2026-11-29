import os
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lipqp.network import ReLUNet  # noqa: E402


def random_net(rng, d, widths, p, wden=(1, 2, 3), wmax=6, bmax=4, bias=True):
    """Random ReLU network with small rational data."""
    dims = [d] + list(widths) + [p]
    W = [[[Fr(rng.randint(-wmax, wmax), rng.choice(wden)) for _ in range(dims[i])]
          for _ in range(dims[i + 1])] for i in range(len(dims) - 1)]
    b = [[Fr(rng.randint(-bmax, bmax), 2) if bias else Fr(0) for _ in range(dims[i + 1])]
         for i in range(len(dims) - 1)]
    return ReLUNet(W, b)


def rng(seed):
    return random.Random(seed)
