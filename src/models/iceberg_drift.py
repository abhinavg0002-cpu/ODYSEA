import numpy as np

# Physical constants
ALPHA = 0.95        # fraction of ocean current velocity iceberg follows
BETA = 0.02          # fraction of wind velocity iceberg follows
CORIOLIS_F = -1.4e-4  # Coriolis parameter at ~70°S (negative = Southern Hemisphere)

def compute_drift_velocity(current_u, current_v, wind_u, wind_v):
    """
    Given ocean current and wind components at a point,
    return the iceberg's predicted drift velocity (u, v) in m/s.
    """
    # Base velocity: mostly ocean current, small wind contribution
    drift_u = ALPHA * current_u + BETA * wind_u
    drift_v = ALPHA * current_v + BETA * wind_v

    # Coriolis deflection: rotate velocity slightly (simplified)
    deflection_angle = CORIOLIS_F * 3600  # approx effect per hour, simplified
    cos_a, sin_a = np.cos(deflection_angle), np.sin(deflection_angle)
    deflected_u = drift_u * cos_a - drift_v * sin_a
    deflected_v = drift_u * sin_a + drift_v * cos_a
    return deflected_u, deflected_v