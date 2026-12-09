import pytest
from pipeline.evaluate_independent import check_quality_gate

@pytest.mark.parametrize(
    "macro_f1, invalid_rejection_rate, expected",
    [
        (0.90, 1.0, True),
        (0.75, 1.0, True),
        (0.7499, 1.0, False),
        (0.90, 0.75, False),
        (0.60, 0.50, False),
        (1.0, 1.0, True),
        (0.0, 1.0, False),
    ]
)
def test_quality_gate(macro_f1, invalid_rejection_rate, expected):
    metrics = {
        "eval_macro_f1": macro_f1,
        "invalid_rejection_rate": invalid_rejection_rate,
    }

    assert check_quality_gate(metrics) == expected