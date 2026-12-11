"""Single-attacker football training referee; explicit subset, not a full match referee."""
from dataclasses import asdict, dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np


@dataclass(frozen=True)
class Field:
    half_length: float = 7.
    half_width: float = 4.5
    goal_half_width: float = 1.3
    goal_height: float = 1.
    ball_radius: float = .1


def boundary_crossing(previous, current, field=Field()):
    """Earliest whole-ball line crossing during a physics step, including height.

    Sphere clearance at the goal mouth is conservative at posts/crossbar. The
    field is the scaled Q1 pitch, not IFAB regulation full-size field dimensions.
    """
    a,b=np.asarray(previous,dtype=float),np.asarray(current,dtype=float)
    candidates=[]
    for axis,extent in ((0,field.half_length),(1,field.half_width)):
        for sign in (-1,1):
            plane=extent+field.ball_radius
            if sign*b[axis]<=plane: continue
            fraction=(plane-sign*a[axis])/(sign*(b[axis]-a[axis])) if sign*a[axis]<=plane else 0.
            point=a+np.clip(fraction,0,1)*(b-a)
            event='throw_in' if axis==1 else ('goal_kick' if sign==1 else 'corner_kick')
            if axis==0 and abs(point[1])+field.ball_radius<=field.goal_half_width+1e-9 and point[2]+field.ball_radius<=field.goal_height+1e-9:
                event='goal' if sign==1 else 'own_goal'
            candidates.append((float(fraction),event,point.tolist()))
    return min(candidates,key=lambda c:c[0]) if candidates else None


class Referee:
    """Stop at first rule event. All distal arm contact is disallowed in this drill.

    This is stricter than IFAB's context-dependent handball judgement; shoulder
    contacts are not classified as handball. Fouls involving opponents, offside,
    restarts and goalkeeper privileges need a multi-player environment.
    """
    profile='ifab-inspired-single-attacker-conservative-arm-v1'

    def __init__(self, model, data, field=Field()):
        self.field=field
        self.ball=model.geom('soccer_ball').id
        self.event=None;self.event_time=None;self.crossing=None
        self.previous=None
        # Distal shoulder-yaw links are upper arms; elbow links contain forearms.
        self.arm_geoms={i for i in range(model.ngeom) if any(t in model.body(model.geom_bodyid[i]).name
                         for t in ('shoulder_yaw_link','elbow_link','hand_link'))}
        self.events=[]

    def reset(self, ball_position):
        self.previous=np.array(ball_position,dtype=float).copy()
        self.event=None;self.event_time=None;self.crossing=None;self.events=[]

    def update(self, data, ball_position):
        if self.event: return self.event
        current=np.asarray(ball_position,dtype=float)
        # Rejecting any distal-arm contact is a documented conservative drill constraint.
        for contact in data.contact:
            if contact.dist>0 or contact.efc_address<0 or self.ball not in contact.geom: continue
            other=int(contact.geom[0] if contact.geom[1]==self.ball else contact.geom[1])
            if other in self.arm_geoms:
                self.event='illegal_arm_contact'
                break
        crossed=boundary_crossing(self.previous,current,self.field)
        if not self.event and crossed:
            _,self.event,self.crossing=crossed
        self.previous=current.copy()
        if self.event:
            self.event_time=float(data.time)
            self.events.append(dict(event=self.event,time=self.event_time,ball_position=current.tolist(),crossing=self.crossing))
        return self.event


def make_rules_model(source):
    """Load the pinned scene in memory, adding collision crossbars to both goals."""
    import mujoco
    source=Path(source)
    root=ET.parse(source).getroot()
    root.find('compiler').set('meshdir',str(source.parent/'meshes'))
    for node in root.iter():
        if 'file' in node.attrib and node.tag!='mesh':
            node.set('file',str(source.parent/node.attrib['file']))
    world=root.find('worldbody')
    for sign in (-1,1):
        ET.SubElement(world,'geom',dict(name=f'rules_crossbar_{sign}',type='box',
            pos=f'{sign*7.3} 0 1.025',size='.3 1.3 .025',rgba='0.96 0.97 0.95 1'))
    return mujoco.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))


def profile_document():
    return dict(profile=Referee.profile,field=asdict(Field()),
        sources=['https://www.theifab.com/laws/latest/the-ball-in-and-out-of-play/',
                 'https://www.theifab.com/laws/latest/determining-the-outcome-of-a-match/',
                 'https://www.theifab.com/laws/latest/fouls-and-misconduct/'],
        limitations=['Scaled Q1 field; not full-size IFAB field',
                     'All distal arm contacts prohibited as a conservative training restriction',
                     'Shoulder contacts excluded from arm classification',
                     'No opponents, team-mates or goalkeeper: offside and interpersonal fouls not evaluated',
                     'Stops at out/goal/foul; records restart type but does not execute restarts',
                     'Not certified for any RoboCup or other competition'])
