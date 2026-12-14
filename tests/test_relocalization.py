import numpy as np
import pytest

from src.vio.euroc import datasets_root, load_sequence
from src.vio.frontend import FrontendConfig, MonoVO

needs_v1 = pytest.mark.skipif(not (datasets_root() / "vicon_room1/V1_01_easy/mav0").is_dir(),
                              reason="EuRoC V1_01_easy not downloaded")


@needs_v1
@pytest.mark.parametrize("enabled", [True, False])
def test_forced_loss_relocalizes_into_the_old_session(enabled):
    """Blank frames break tracking; with relocalisation the same session (id, map, scale)
    continues afterwards, close to where it was lost; without it a new session starts."""
    seq = load_sequence("V1_01_easy")
    vo = MonoVO(seq.cam.K, seq.cam.dist, FrontendConfig(reloc_enabled=enabled))
    for i in range(300):
        fr = vo.process(seq.load_image(i))
    assert fr.ok
    sess, c_before = fr.session, fr.c_w
    blank = np.full_like(seq.load_image(0), 128)
    for _ in range(4):
        assert not vo.process(blank).ok
    states = []
    for i in range(304, 330):
        fr = vo.process(seq.load_image(i))
        states.append(fr.state)
        if fr.ok:
            break
    if enabled:
        assert "relocalized" in states
        assert fr.session == sess and vo.n_reloc == 1
        assert np.linalg.norm(fr.c_w - c_before) < 0.5 * (vo.last_median_depth or 1.0)
    else:
        assert "relocalized" not in states
        assert vo.session != sess
