from types import SimpleNamespace

import numpy as np
import pytest

from wp3_live.contract import track_dimensions
from wp3_live.config import BlockSpec
from wp3_live.tiling import Placement, refine_group


BLOCK = SimpleNamespace(major_m=0.075, minor_m=0.025, height_m=0.015)


def test_measured_footprint_keeps_stack_thickness():
    fit = SimpleNamespace(dims_mm=(47.0, 120.0), z_center_m=0.0225, z_top_m=0.030)
    length, width, height, source = track_dimensions(fit, BLOCK)
    assert (length, width, height) == pytest.approx((0.120, 0.047, 0.015))
    assert source == "measured"


@pytest.mark.parametrize("dims", [(), (float("nan"), 20.0), (500.0, 20.0)])
def test_invalid_footprint_uses_labelled_prior(dims):
    assert track_dimensions(SimpleNamespace(dims_mm=dims), BLOCK)[3] == "fallback_prior"


def test_tiled_fit_labels_template_dimensions_as_configured():
    block = BlockSpec()
    placement = Placement(cx=0.0, cy=0.0, yaw=0.0, score=1.0)
    [(fit, _, _)] = refine_group([placement], np.array([[0.0, 0.0, 0.015]]), np.empty((0, 2)), block)
    assert track_dimensions(fit, block) == (block.major_m, block.minor_m, block.height_m, "configured_prior")
