import pytest
from app.validation import is_valid_text

@pytest.mark.parametrize("text", [
    "Не работает банковская карта",
    "Хочу оформить кредит",
    "Перевод на сумму 5000 рублей",
    "  Не могу войти в приложение  ",
])
def test_valid_text(text):
    assert is_valid_text(text) is True

@pytest.mark.parametrize("text", [
    "",
    "   ",
    "987654321",
    "*&%$#@",
    None,
    123,
    [],
])
def test_invalid_text(text):
    assert is_valid_text(text) is False

@pytest.mark.parametrize("length, expected", [
    (499, True),
    (500, True),
    (501, False),
    (10000, False),
])
def test_text_length(length, expected):
    text = "а" * length

    assert is_valid_text(text) is expected