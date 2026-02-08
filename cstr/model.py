import numpy as np

class CSTRModel:
    """
    Non-isothemal CSTR model with first order exothermic reaction A -> B
    State vector:
        x[0] = CA (mol/L)
        x[1] = T (K)

    Control input:
        u = Tc (coolant Temperature, K)
    """

    def __init__(self, params) -> None:
        self.p = params

    def reaction_rate(self, T):
        """
        Arrhenius Rate constant
        """
        return self.p.k0 * np.exp(-self.p.E_over_R / T)

    def derivatives(self, t, x, Tc, CA0 = None, T0 = None):
        """
        Compute time derivate of states

        Parameters
        ===============================
        t : float
            Current time
        x : array-like
            [CA, T]
        Tc : float
            Coolant temperature
        CA0 : float or None
            Feed Concentration disturbance
        T0 : float or None
            Feed temperature disturbance
        """

        CA, T = x

        ## Use default feed values if not permitted
        if CA0 is None:
            CA0 = self.p.CA0
        if T0 is None:
            T0 = self.p.T0

        V = self.p.V
        F = self.p.F
        UA = self.p.UA
        rhoCp = self.p.rhoCp
        dH = self.p.dH

        # reaction rate;
        k = self.reaction_rate(T)
        
        # --- Mass Balances ---
        dCA_dt = (F/V)*(CA0 - CA) - k*CA

        # --- Energy Balances ---
        dT_dt = ((F/V)*(CA0 - CA)
                 + (-dH / rhoCp)*k*CA
                 + (UA/rhoCp*V)*(Tc - T)
                 )
        
        return np.array(dCA_dt, dT_dt)


