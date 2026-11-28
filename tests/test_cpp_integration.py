import numpy as np
import pytest

from lunar_surface_mapping import sum_array


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (np.array([1.5, 2.0, -0.5], dtype=np.float64), 3.0),
        (np.array([[1, 2], [3, 4]], dtype=np.int16), 10.0),
        (np.array([], dtype=np.float64), 0.0),
        (np.array([1.0, 3.0, 5.0, 7.0])[::2], 6.0),
    ],
)
def test_sum_array_accepts_numpy_arrays(values: np.ndarray, expected: float) -> None:
    assert sum_array(values) == pytest.approx(expected)
