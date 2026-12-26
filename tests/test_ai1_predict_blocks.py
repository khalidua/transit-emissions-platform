import lightgbm as lgb
import numpy as np
import pytest

from src.ai1.phase2_2 import train


@pytest.mark.parametrize("stopped_early", [False, True])
def test_block_prediction_equals_a_normal_prediction(stopped_early):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(3000, 6)).astype("f4")
    y = x[:, 0] * 3 + rng.normal(size=3000)
    m = lgb.train({"objective": "quantile", "alpha": 0.5, "verbose": -1, "num_threads": 2}, lgb.Dataset(x, y), 130)
    if stopped_early:
        m.best_iteration = 70
    expected = m.predict(x, num_iteration=70 if stopped_early else 130)
    assert np.allclose(train.predict(m, x[:, :4], x[:, 4:], chunk=700), expected, rtol=0, atol=1e-9)
