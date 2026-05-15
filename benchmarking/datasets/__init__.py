"""
Dataset registry.

To register a new dataset adapter:
  1. Import its class here.
  2. Add an entry to REGISTRY mapping a CLI name to the class.

The CLI --dataset flag matches against REGISTRY keys.
"""

from __future__ import annotations

from .asvspoof2019 import ASVspoof2019LA
from .asvspoof2021 import ASVspoof2021DF, ASVspoof2021LA
from .codecfake import CodecFakeA1
from .dfadd import DFADD
from .in_the_wild import InTheWild

REGISTRY: dict[str, type] = {
    "asvspoof2019-la": ASVspoof2019LA,
    "asvspoof2021-la": ASVspoof2021LA,
    "asvspoof2021-df": ASVspoof2021DF,
    "in-the-wild": InTheWild,
    "dfadd": DFADD,
    "codecfake-a1": CodecFakeA1,
}
