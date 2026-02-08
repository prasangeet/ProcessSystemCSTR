# config.py
# Central configuration for AI-based CSTR Control Project

from dataclasses import dataclass


# ==============================
# CSTR Physical Parameters
# ==============================

@dataclass
class CSTRParams:
    # ----- Reactor geometry -----
    V: float = 100.0          # Reactor volume (L)
    F: float = 100.0          # Volumetric flowrate (L/min)

    # ----- Feed conditions -----
    CA0: float = 1.0          # Feed concentration (mol/L)
    T0: float = 350.0         # Feed temperature (K)

    # ----- Reaction kinetics -----
    k0: float = 7.2e10        # Pre-exponential factor (1/min)
    E_over_R: float = 8750.0  # Activation energy / R (K)

    # ----- Thermodynamics -----
    dH: float = -5e4          # Heat of reaction (J/mol) (negative = exothermic)
    rhoCp: float = 500.0      # Density * heat capacity (J/(L·K))

    # ----- Heat transfer -----
    UA: float = 5e4           # Overall heat transfer coefficient * area (J/(min·K))


# ==============================
# Simulation Settings
# ==============================

@dataclass
class SimulationParams:
    dt: float = 0.05          # Time step (min)
    t_final: float = 50.0     # Total simulation time (min)

    # Initial reactor state
    initial_CA: float = 0.5   # Initial concentration (mol/L)
    initial_T: float = 330.0  # Initial temperature (K)


# ==============================
# Control Settings
# ==============================

@dataclass
class ControlParams:
    # Control target
    T_setpoint: float = 365.0     # Desired reactor temperature (K)

    # Actuator limits (coolant temperature bounds)
    Tc_min: float = 250.0
    Tc_max: float = 400.0


# ==============================
# PID Default Gains
# ==============================

@dataclass
class PIDParams:
    Kp: float = 8.0
    Ki: float = 1.5
    Kd: float = 0.0


# ==============================
# AI / ML Model Settings (for later)
# ==============================

@dataclass
class AIParams:
    state_dim: int = 2        # [CA, T]
    action_dim: int = 1       # Tc

    hidden_dim: int = 64
    learning_rate: float = 1e-3

    dataset_size: int = 20000
    train_split: float = 0.8

