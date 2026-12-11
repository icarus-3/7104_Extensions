"""Keep passive-viewer resets from corrupting an ongoing task's sensor history."""
import mujoco
import numpy as np


class ViewerStateGuard:
    def __init__(self,model,data):
        self.model,self.data=model,data
        self.spec=mujoco.mjtState.mjSTATE_INTEGRATION
        self.saved=np.empty(mujoco.mj_stateSize(model,self.spec))

    def sync(self,viewer):
        before=float(self.data.time)
        mujoco.mj_getState(self.model,self.data,self.saved,self.spec)
        viewer.sync()
        reset=float(self.data.time)<before-1e-9
        if reset:
            # End this attack at the last coherent state. Never keep an old
            # recurrent history/referee attached to the viewer's default pose.
            mujoco.mj_setState(self.model,self.data,self.saved,self.spec)
            mujoco.mj_forward(self.model,self.data)
        return reset
