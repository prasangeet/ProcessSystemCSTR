# cstr/simulator.py
# Time-domain simulator for CSTR using explicit Euler integration

import numpy as np


class CSTRSimulator:
    """
    Handles:
    - state storage
    - time stepping
    - controller interaction
    - disturbance injection
    - data logging
    """

    def __init__(self, model, sim_params, control_params, disturbance_fn=None):
        self.model = model
        self.sim_params = sim_params
        self.control_params = control_params
        self.disturbance_fn = disturbance_fn

    # ---------- helpers ----------

    def clamp(self, value, vmin, vmax):
        return max(vmin, min(vmax, value))

    # ---------- main run ----------

    def run(self, controller=None):
        dt = self.sim_params.dt
        tf = self.sim_params.t_final

        n_steps = int(tf / dt) + 1

        # ----- allocate logs -----
        time_log = np.zeros(n_steps)
        state_log = np.zeros((n_steps, 2))   # [CA, T]
        Tc_log = np.zeros(n_steps)

        # ----- initial state -----
        state = np.array([
            self.sim_params.initial_CA,
            self.sim_params.initial_T
        ], dtype=float)

        t = 0.0

        # ----- simulation loop -----
        for k in range(n_steps):

            CA, T = state

            # ---- get disturbance ----
            if self.disturbance_fn is None:
                CA0 = None
                T0 = None
            else:
                CA0, T0 = self.disturbance_fn(t)

            # ---- controller ----
            if controller is None:
                Tc = self.control_params.T_setpoint  # simple default
            else:
                Tc = controller.compute_action(
                    state=state,
                    t=t,
                    setpoint=self.control_params.T_setpoint
                )

            # ---- actuator limits ----
            Tc = self.clamp(
                Tc,
                self.control_params.Tc_min,
                self.control_params.Tc_max
            )

            # ---- log ----
            time_log[k] = t
            state_log[k] = state
            Tc_log[k] = Tc

            # ---- model derivatives ----
            dx = self.model.derivatives(
                t=t,
                x=state,
                Tc=Tc,
                CA0=CA0,
                T0=T0
            )

            # ---- integrate (Euler step) ----
            state = state + dt * dx

            # prevent negative concentration (numerical safety)
            state[0] = max(state[0], 0.0)

            t += dt

        return {
            "time": time_log,
            "CA": state_log[:, 0],
            "T": state_log[:, 1],
            "Tc": Tc_log,
        }

