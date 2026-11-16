import pytest

from src.nlp.ner import EntityExtractor


@pytest.fixture(scope="module")
def ner():
    return EntityExtractor()


def test_finds_tracked_company_with_canonical_id(ner):
    ents = ner.extract("Reliance Industries shares fall 2% after Jio Platforms listing")
    companies = [e["normalized"] for e in ents if e["type"] == "COMPANY"]
    assert companies == ["RELIANCE"]


def test_finds_money_and_percent(ner):
    ents = ner.extract("Infosys reported revenue of Rs 40,000 crore, up 8.9%")
    types = {e["type"] for e in ents}
    assert "COMPANY" in types
    assert "PERCENT" in types


def test_tracked_company_not_repeated_as_org(ner):
    ents = ner.extract("Tata Motors Share Price Rises 4% After Takeover Bid for Iveco")
    assert not any(e["type"] == "ORG" and "tata motors" in e["normalized"] for e in ents)
