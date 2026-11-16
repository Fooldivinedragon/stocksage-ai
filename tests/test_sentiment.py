import pytest

from src.nlp.sentiment import FinBertSentiment


@pytest.fixture(scope="module")
def model():
    return FinBertSentiment()


def test_clear_examples(model):
    preds = model.predict([
        "Company reports a significant decline in quarterly operating profit.",
        "Net profit rose 25% and the company raised its full-year guidance.",
        "The annual general meeting will be held on 12 August.",
    ])
    assert [p["label"] for p in preds] == ["negative", "positive", "neutral"]


def test_probabilities_sum_to_one(model):
    p = model.predict(["Infosys shares fall 5% after weak guidance"])[0]
    assert set(p) == {"positive", "negative", "neutral", "label"}
    assert abs(p["positive"] + p["negative"] + p["neutral"] - 1) < 1e-3


def test_empty_input(model):
    assert model.predict([]) == []
