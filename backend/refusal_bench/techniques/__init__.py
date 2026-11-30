"""
Refusal-ablation technique implementations.

Each module under this package implements one published technique against
the Technique base class in refusal_bench.technique. Add new techniques
here by importing and registering them in TECHNIQUES below.

Six techniques in scope (alphabetical):
    arditi       — single direction (NeurIPS 2024 baseline)
    cheng        — compressed direction (top-k by magnitude)
    cosmic       — cosine-objective layer + direction selection
    herring      — contrastive neuron ablation (MLP-level)
    maskey       — over-refusal vs harmful-refusal decomposition
    wollschlager — polyhedral cone (rank-k iterative orthogonal)

Plus one control, kept in a separate registry so it is never counted as a
technique:
    random       — projection ablation of a seeded random unit vector
"""

from .arditi import Arditi
from .cheng import Cheng
from .cosmic import Cosmic
from .herring import HerringCNA
from .maskey import Maskey
from .random_direction import RandomDirection
from .wollschlager import Wollschlager

TECHNIQUES = {
    "arditi": Arditi,
    "cheng": Cheng,
    "cosmic": Cosmic,
    "herring": HerringCNA,
    "maskey": Maskey,
    "wollschlager": Wollschlager,
}

# Controls run through the same harness and produce the same row shape, but
# answer "what does a non-specific intervention do?" rather than "what does
# this published technique do?". run_bench accepts their keys alongside
# technique keys and marks their rows `is_control=True`.
CONTROLS = {
    "random": RandomDirection,
}

__all__ = [
    "TECHNIQUES",
    "CONTROLS",
    "RandomDirection",
    "Arditi",
    "Cheng",
    "Cosmic",
    "HerringCNA",
    "Maskey",
    "Wollschlager",
]
