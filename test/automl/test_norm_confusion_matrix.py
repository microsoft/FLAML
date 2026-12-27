import numpy as np

from flaml.automl.ml import norm_confusion_matrix


def test_predicted_only_class_has_zero_row():
    with np.errstate(invalid="raise", divide="raise"):
        matrix = norm_confusion_matrix(np.array([0, 0, 1]), np.array([0, 2, 1]))

    np.testing.assert_allclose(matrix, [[0.5, 0, 0.5], [0, 1, 0], [0, 0, 0]])
