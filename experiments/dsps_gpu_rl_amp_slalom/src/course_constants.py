"""Course geometry and timing shared between CPU evaluation and GPU training."""

# Official Q1 course constants (matching score_course.py & referee_v2.py)
ORIGIN_XY = (-3.1899763, 2.40265009)
GATES_XY = (
    (-2.000, 2.418),  # Pole 1: pass LEFT  (+1)
    ( 0.024, 2.546),  # Pole 2: pass RIGHT (-1)
    ( 1.839, 2.517),  # Pole 3: pass LEFT  (+1)
)
GATE_SIGNS = (1.0, -1.0, 1.0)
END_XY = (2.9224544, 2.48574656)
END_HALF_WIDTH = 0.50
CONTROL_RADIUS = 0.45
BALL_RADIUS = 0.10
POLE_RADIUS = 0.04
PELVIS_MASS = 16.917288
BALL_MASS = 0.43
DT_CTRL = 0.02
DECIMATION = 10
ACTION_SCALE = 0.5
HISTORY_LEN = 5

# Exact goal geometry from field-imu.xml
GOAL_X = 7.05
GOAL_HALF_WIDTH = 1.28       # physical posts inner edges at +-1.30 m
GOAL_POST_LEFT = (7.05, 1.35)
GOAL_POST_RIGHT = (7.05, -1.35)
GOAL_CENTER_XY = (7.05, 0.0)
GOAL_TARGET_XY = (7.32, 0.0) # slightly inside net
GOAL_MAX_Z = 1.00            # crossbar at 1.05 m
POST_GOAL_HOLD_TICKS = 125   # 2.50 seconds calm upright balance after goal!
