"""Separate a shot request, an actual kick, and a qualifying final shot."""


def confirmed_kick(release):
    return bool(release and release.get('foot_impulse_ns',0.)>=.01
                and release.get('goalward_speed_gain',0.)>=.05
                and release.get('goalward_speed',0.)>.2)


def qualifying_final_shot(release,initial_quality,dribble_required):
    if not confirmed_kick(release):return False
    if not dribble_required:return True
    return bool(release.get('controlled_displacement_before_contact_m',0.)>=1.
        and release.get('controlled_seconds_before_contact',0.)>=.5
        and release.get('touches_before_contact',0)>=2
        and release.get('contact_start_quality',0.)>=initial_quality+.1)
