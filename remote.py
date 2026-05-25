# from . import runner_t2, utils_t2
import runner_t2, utils_t2

# TODO: Wrap TeamRunner and Team in ray if possible
try:
    import ray

    @ray.remote
    class RayMatch(runner_t2.Match):
        pass

    @ray.remote
    class RayTeamRunner(runner_t2.TeamRunner):
        pass

    @ray.remote
    class RayStateRecorder(utils_t2.StateRecorder):
        pass

    @ray.remote
    class RayDataRecorder(utils_t2.DataRecorder):
        pass

    @ray.remote
    class RayVideoRecorder(utils_t2.VideoRecorder):
        pass

    RayMatchException = ray.exceptions.RayTaskError

    get = ray.get
    init = ray.init

except ImportError:
    ray = None
