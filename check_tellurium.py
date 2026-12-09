"""Spyder-friendly V2 installation check. No package installation is performed."""
import sys
import numpy
import matplotlib

print("\nBIOEN 537 — Milestone 3 CONSOLIDATED (December 5, 2026) software check")
print("Python:", sys.version.split("|")[0].strip())
print("Interpreter:", sys.executable)
print("NumPy:", numpy.__version__)
print("Matplotlib:", matplotlib.__version__)

try:
    import tellurium as te
    print("Tellurium:", getattr(te, "__version__", "installed (version unavailable)"))
    test = te.loada("J1: -> A; k; J2: A -> ; d*A; A = 0; k = 2; d = 0.1")
    test.setIntegrator("gillespie")
    test.integrator.variable_step_size = True
    # Tellurium 2.2.13.1: second parameter is resetModel (bool), not a name.
    test.setSeed(12345)
    test.resetToOrigin()
    trajectory = test.gillespie(0, 5, selections=["time", "A"])
    print("Tellurium stochastic engine: working")
    print("Reference result shape:", trajectory.shape)
    print("First five rows:\n", trajectory[:5])
except Exception as error:
    print("Tellurium preflight: could not complete.")
    print(type(error).__name__ + ":", error)
    print("Share this text before installing or changing any packages.")
