"""Compare a completed local rerun against the archived numerical panels."""
import json
from math import isclose
from pathlib import Path

here = Path(__file__).resolve().parent
for name in ("phase_checks.json", "crossover_checks.json"):
    saved, new = (json.loads((d / name).read_text())
                  for d in (here.parent / "data", here))
    assert new["complete"] and not new["resource_cap"], name
    for panel, rows in saved.items():
        if not isinstance(rows, list):
            continue
        for i, (a, b) in enumerate(zip(rows, new[panel], strict=True)):
            for key in ("L", "M", "target_t", "c", "status",
                        "numerically_resolved", "n"):
                assert a.get(key) == b.get(key), (panel, i, key)
            if "eps" in a:
                assert isclose(a["eps"], b["eps"], rel_tol=2e-15), (panel, i)
            for u, v in zip(a.get("orders", []), b.get("orders", []), strict=True):
                for key in ("D", "D_rev", "V", "H2", "logD", "D_over_Debye"):
                    if key in u:
                        assert isclose(u[key], v[key], rel_tol=1e-6), (panel, i, key)
            for u, v in zip(a.get("grids", []), b.get("grids", []), strict=True):
                assert u["h"] == v["h"]
                for key in ("MAP_discrete_tie_low", "MAP_discrete_tie_high"):
                    assert isclose(u[key], v[key], abs_tol=1e-7), (panel, i, key)
        print(panel, len(rows), "rows passed")
