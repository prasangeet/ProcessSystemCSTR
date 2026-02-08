import numpy as np 

class PIDController:
    """
    PID controller for reactor temperature control 

    Uses error = setpoint - measured temperature
    Output = coolant temperature
    """

    def __init__(self, pid_params, control_params, dt) -> None:
        self.Kp = pid_params.Kp
        self.Ki = pid_params.Ki
        self.Kd = pid_params.Kd

        self.dt = dt

        self.Tc_min = control_params.Tc_min
        self.Tc_max = control_params.Tc_max

        self.integral = 0.0
        self.prev_error = 0.0
        self.initialized = False


    def clamp(self, value, vmin, vmax):
        return max(vmin, min(vmax, value))
    

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.initialized = False

    def compute_action(self, state, t, setpoint):
        """
        Parameters
        ----------
        state: array-like
            [CA, T]
        t : float
            current time (not used but kept for interface consistancy)
        setpoint: float
            desired reactor temperature
        """

        T = state[1]
        
        # ----- error -----
        error = setpoint - T
        
        # ----- integral -----
        self.integral += error * self.dt

        # ----- derivative -----
        if not self.initialized:
            derivative = 0.0
            self.initialized = True
        else:
            derivative = (error - self.prev_error) / self.dt

        Tc = (
            self.Kp * error
            + self.Ki * self.integral
            + self.Kd * derivative
        )

        # ----- saturation -----
        Tc_sat = self.clamp(Tc, self.Tc_min, self.Tc_max)

        # ----- anti-windup (back calculation) -----
        if Tc != Tc_sat:
            # undo last integral step of saturated
            self.integral -= error * self.dt

        self.prev_error = error

        return Tc_sat
