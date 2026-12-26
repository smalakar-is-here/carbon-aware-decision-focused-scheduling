"""Import-path bootstrap.

The runtime core (``runtime/01_DFL/core``) and the oracle core
(``oracle/02_ORACLE/core``) ship identical copies of ``models``, ``scheduler``
and ``evaluation`` but *different* ``experiments`` packages.  The scenario
suite and Greedy-CA-ST live only in the oracle core.  To avoid shadowing,
the runtime core stays first on ``sys.path``, the oracle core is appended
(only ``baselines`` is resolved from it), and ``experiments/scenario_suite.py``
is loaded from its file under a private module name.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

CORE = Path(__file__).resolve().parents[1]                 # runtime/01_DFL/core
SHARED = Path(__file__).resolve().parents[4]               # 03_SHARED
ORACLE_CORE = SHARED / "oracle" / "02_ORACLE" / "core"


def ensure_paths() -> None:
    if str(CORE) not in sys.path:
        sys.path.insert(0, str(CORE))
    if str(ORACLE_CORE) not in sys.path:
        sys.path.append(str(ORACLE_CORE))


_SUITE = None


def scenario_suite():
    """Return the oracle-core ``experiments.scenario_suite`` module (unchanged)."""
    global _SUITE
    if _SUITE is None:
        ensure_paths()
        name = "rq_campaign._oracle_scenario_suite"
        spec = importlib.util.spec_from_file_location(
            name, ORACLE_CORE / "experiments" / "scenario_suite.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _SUITE = mod
    return _SUITE


def greedy_ca_st(scenario):
    ensure_paths()
    from baselines.greedy_ca_st import greedy_ca_st as g
    return g(scenario)


ensure_paths()


_ORACLE = None


def certified_oracle():
    """Return the oracle-core ``decision_focused.certified_oracle`` module (unchanged).

    The runtime core ships its own ``decision_focused`` package without this file,
    so it is loaded from its path under a private name; its imports
    (``decision_focused.preference``, ``evaluation``, ``models``, ``scheduler``)
    resolve to the runtime-core copies, which are byte-identical to the oracle core's.
    """
    global _ORACLE
    if _ORACLE is None:
        ensure_paths()
        name = "rq_campaign._oracle_certified_oracle"
        spec = importlib.util.spec_from_file_location(
            name, ORACLE_CORE / "decision_focused" / "certified_oracle.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        _ORACLE = mod
    return _ORACLE
