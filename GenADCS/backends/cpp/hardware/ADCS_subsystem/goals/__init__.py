"""C++ backend attitude-reference goals for ADCS controllers."""

from .._adcs_subsystem import (
    AlongTrackGoal,
    AngularRateGoal,
    AntiBFieldGoal,
    BFieldGoal,
    CoordinateFMCGoal,
    CoordinateGoal,
    CrossTrackGoal,
    Goal,
    NadirGoal,
    NoGoal,
    PerpBFieldGoal,
    QuaternionGoal,
    SunGoal,
    TwoVectorGoal,
    VectorGoal,
    VelocityGoal,
    ZenithGoal,
)

nogoal = NoGoal
quaterniongoal = QuaternionGoal
vectorgoal = VectorGoal
twovectorgoal = TwoVectorGoal
angularrategoal = AngularRateGoal
nadirgoal = NadirGoal
zenithgoal = ZenithGoal
alongtrackgoal = AlongTrackGoal
crosstrackgoal = CrossTrackGoal
velocitygoal = VelocityGoal
coordinategoal = CoordinateGoal
sungoal = SunGoal
coordinatefmcgoal = CoordinateFMCGoal
bfieldgoal = BFieldGoal
antibfieldgoal = AntiBFieldGoal
perpbfieldgoal = PerpBFieldGoal

__all__ = [
    "Goal",
    "NoGoal", "QuaternionGoal", "VectorGoal", "TwoVectorGoal", "AngularRateGoal",
    "NadirGoal", "ZenithGoal", "AlongTrackGoal", "CrossTrackGoal", "VelocityGoal",
    "CoordinateGoal", "SunGoal", "CoordinateFMCGoal",
    "BFieldGoal", "AntiBFieldGoal", "PerpBFieldGoal",
    "nogoal", "quaterniongoal", "vectorgoal", "twovectorgoal", "angularrategoal",
    "nadirgoal", "zenithgoal", "alongtrackgoal", "crosstrackgoal", "velocitygoal",
    "coordinategoal", "sungoal", "coordinatefmcgoal",
    "bfieldgoal", "antibfieldgoal", "perpbfieldgoal",
]
