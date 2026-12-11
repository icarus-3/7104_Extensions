"""Directional physical reward; no privileged inputs are supplied to the actor."""
import numpy as np


def directional_reward(*, distance_before, distance, goal_before, goal_distance,
                       ball_xy, ball_velocity, touched, first_touch, tilt_cost,
                       action_delta, torque_fraction, elapsed, cause, verified):
    to_goal=np.array([7.,0.])-np.asarray(ball_xy)
    unit=to_goal/max(float(np.linalg.norm(to_goal)),1e-9)
    velocity=np.asarray(ball_velocity)
    forward=float(unit@velocity)
    lateral=float(unit[0]*velocity[1]-unit[1]*velocity[0])
    # A glancing touch does not end the incentive to get close to the ball.
    shot_released=touched and forward>.5 and abs(lateral)<forward*.5
    approach=0. if shot_released else 3.*float(np.clip(distance_before-distance,-.1,.1))
    reward=.02*(.5-2.*tilt_cost-.05*torque_fraction)
    reward+=approach
    if touched:
        reward+=5.*float(np.clip(goal_before-goal_distance,-.2,.2))
        reward+=.02*(2.*float(np.clip(forward,0.,2.))-3.*min(lateral*lateral,4.))
    reward+=.25 if first_touch else 0.
    reward-=.02*action_delta
    # Standing still beyond the grace period cannot collect an alive bonus.
    if elapsed>2 and not touched and distance>.45: reward-=.02*.6
    reward+=50. if verified else 0.
    reward-=20. if cause in ('fall','invalid') else (12. if cause=='out' else 0.)
    return float(reward)
