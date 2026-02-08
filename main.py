# main.py

import numpy as np
import matplotlib.pyplot as plt

from config import CSTRParams, SimulationParams, ControlParams, PIDParams
from cstr.model import CSTRModel
from cstr.simulator import CSTRSimulator
from controllers.pid_controller import PIDController


# ---------- optional disturbance ----------

def disturbance(t):
    """
    Example disturbance: step change in feed temperature
    """
    if t < 20:
        return None, None
    else:
        CA0 = 1.0
        T0 = 360.0
        return CA0, T0


# ---------- main run ----------

def main():

    # ----- load parameters -----
    cstr_params = CSTRParams()
    sim_params = SimulationParams()
    control_params = ControlParams()
    pid_params = PIDParams()

    # ----- build model -----
    model = CSTRModel(cstr_params)

    # ----- build simulator -----
    simulator = CSTRSimulator(
        model=model,
        sim_params=sim_params,
        control_params=control_params,
        disturbance_fn=disturbance
    )

    # ----- build PID controller -----
    pid = PIDController(
        pid_params=pid_params,
        control_params=control_params,
        dt=sim_params.dt
    )

    # ----- run simulation -----
    result = simulator.run(controller=pid)

    time = result["time"]
    CA = result["CA"]
    T = result["T"]
    Tc = result["Tc"]

    # ----- plots -----

    plt.figure()
    plt.plot(time, T, label="Reactor T")
    plt.axhline(control_params.T_setpoint, linestyle="--", label="Setpoint")
    plt.xlabel("Time (min)")
    plt.ylabel("Temperature (K)")
    plt.title("CSTR Temperature Control (PID)")
    plt.legend()
    plt.grid(True)

    plt.figure()
    plt.plot(time, CA, label="CA")
    plt.xlabel("Time (min)")
    plt.ylabel("Concentration (mol/L)")
    plt.title("Reactant Concentration")
    plt.grid(True)

    plt.figure()
    plt.plot(time, Tc, label="Coolant Tc")
    plt.xlabel("Time (min)")
    plt.ylabel("Coolant Temperature (K)")
    plt.title("Control Signal")
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    main()

