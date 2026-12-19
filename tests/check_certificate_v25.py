import json
import math
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

walker = Path(sys.argv[1]).resolve()
with TemporaryDirectory(prefix="diffeq-v25-regression-") as tmp:
    root = Path(tmp)
    matrix = root / "two-state.bin"
    spec = root / "case.spec"
    def run(diagonal, coupling, t, Q, mode, step=False):
        matrix.write_bytes(struct.pack("<8sQQqddQQQIIdd", b"PMRCSR1\0", 2, 2, 0,
                                       diagonal, diagonal, 0, 1, 2, 1, 0, coupling, coupling))
        pattern = "step 0 0" if step else "kernel"
        spec.write_text(f"model csr file={matrix}\ntimes dt={t} T=1\nsensor 0 0 1 0\n"
                        f"source 0 0 1 0\npattern {pattern}\nQ {Q}\ntau 1e-14\nmode {mode}\n")
        return json.loads(subprocess.check_output([walker, spec]))

    for mode in ("horizon", "auto"):
        result = run(-100.01, 100., 5, 150, mode)
        ref = math.exp(-.05) / 2
        error = abs(result["outputs"][0]["re"][-1] - ref)
        cert = result["certificate"]
        assert result["stats"]["max_depth"] == 150 and cert["valid"], result
        assert error <= cert["homogeneous"], (mode, error, cert)
        print(mode, "observed error", error, "bound", cert["homogeneous"])
    result = run(-2., 1., 3, 6, "horizon", step=True)
    ref = ((1-math.exp(-3)) + (1-math.exp(-9))/3)/2
    error = abs(result["outputs"][0]["re"][-1] - ref)
    assert result["certificate"]["valid"] and error <= result["certificate"]["forced_per_unit_input"]
    print("forced error", error, "bound", result["certificate"]["forced_per_unit_input"])
    result = run(800., 1., 1, 0, "horizon")
    assert not result["certificate"]["valid"] and result["stats"]["abort_reason"] == "certificate_out_of_range"
    assert result["outputs"] == []
    print("unrepresentable certificate withheld")
