import numpy as np
import pytest

from src.vio import live, so3
from src.vio.euroc import datasets_root


def test_align_se3_and_sim3():
    rng = np.random.default_rng(0)
    src = rng.normal(size=(50, 3))
    R = so3.exp(np.array([0.3, -0.2, 1.1]))
    t = np.array([1.0, -2.0, 0.5])
    dst = 2.5 * src @ R.T + t
    s, R_e, t_e = live.align(src, dst, with_scale=True)
    assert s == pytest.approx(2.5, rel=1e-9)
    assert np.allclose(R_e, R) and np.allclose(t_e, t)
    s, R_e, _ = live.align(src, src @ R.T + t, with_scale=False)
    assert s == 1.0 and np.allclose(R_e, R)


needs_mh01 = pytest.mark.skipif(not (datasets_root() / "machine_hall/MH_01_easy/mav0").is_dir(),
                                reason="EuRoC MH_01_easy not downloaded")


@needs_mh01
@pytest.mark.parametrize("mode", ["vo", "vio"])
def test_hooks_report_every_frame_and_every_pose(mode):
    seq = live.load_sequence("MH_01_easy")
    events = []
    res = live.run(seq, mode, on_frame=events.append, max_frames=400)
    assert [e["i"] for e in events] == list(range(400))
    traj = res.vio if mode == "vio" else res.vo
    if mode == "vio":
        streamed = [p for e in events for _t, _R, p in e["vio_new"]]
    else:
        streamed = [e["vo_pose"][1] for e in events if e["vo_pose"] is not None]
        assert all(not e["vio_new"] for e in events)
    assert len(streamed) == len(traj.p)
    assert np.allclose(np.array(streamed), np.array(traj.p))


@needs_mh01
def test_should_stop_ends_run_early():
    seq = live.load_sequence("MH_01_easy")
    seen = []
    res = live.run(seq, "vo", on_frame=seen.append, should_stop=lambda: len(seen) >= 30)
    assert len(seen) == 30 and res.stats["stopped"] and res.stats["frames"] == 30
