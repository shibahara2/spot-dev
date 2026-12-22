"""Stage setup and the simulation loop shared by the check scripts. Import only after SimulationApp has started."""

import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
from isaacsim.core.rendering_manager import RenderingManager
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
from isaacsim.storage.native import get_assets_root_path

FRAME_DT = 0.02  # one rendered frame and one policy step

GRID = "/Isaac/Environments/Grid/default_environment.usd"


class World:
    """Owns the loop: every app frame runs 0.02 s of physics, stepping the rig on each physics step."""

    def __init__(self, app, environment: str = GRID) -> None:
        self._app = app
        self._error: Exception | None = None
        self.time = 0.0
        self.rig = None
        stage_utils.set_stage_up_axis("Z")
        stage_utils.set_stage_units(meters_per_unit=1.0)
        stage_utils.add_reference_to_stage(get_assets_root_path() + environment, "/World/Environment")
        stage_utils.define_prim("/World/PhysicsScene", "PhysicsScene")
        SimulationManager.set_physics_sim_device("cpu")

    def add_rig(self, rig) -> None:
        rig.spawn()
        self.rig = rig
        RenderingManager.set_dt(FRAME_DT)
        SimulationManager.set_physics_dt(rig.physics_dt)

    def play(self) -> None:
        self._callback = SimulationManager.register_callback(self._on_physics, IsaacEvents.POST_PHYSICS_STEP)
        app_utils.play()
        self._app.update()

    def _on_physics(self, dt: float, _context) -> None:
        # An exception must not escape a physics callback; frame() raises it instead.
        if self._error is None:
            try:
                self.rig.step(dt)
                self.time += dt
            except Exception as error:  # noqa: BLE001
                self._error = error

    def frame(self) -> None:
        self._app.update()
        if self._error is not None:
            raise RuntimeError("the robot controller failed in a physics step") from self._error
