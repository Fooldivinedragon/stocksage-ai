"""Named entity recognition: spaCy entities + company detection from the alias list.

spaCy finds generic entities (ORG, MONEY, PERCENT, ...). The alias list maps company
mentions like 'RIL' or 'TaMo' to a canonical company_id (entity linking).
"""

import re

import spacy

from src.data.preprocess import detect_companies
from src.utils.helpers import load_config

# Words spaCy often glues onto company names in headlines ("Reliance Industries Share Price")
_TRAILING_NOISE = re.compile(r"\s+(share price|shares?|stock|ltd\.?|limited)\b.*$", re.I)


class EntityExtractor:
    def __init__(self, model_name: str | None = None, companies: list[dict] | None = None):
        cfg = load_config()
        self.nlp = spacy.load(model_name or cfg["models"]["spacy"])
        self.keep = set(cfg["ner"]["keep_labels"])
        self.companies = companies or cfg["companies"]
        self.names = {c["id"]: c["name"] for c in self.companies}

    def extract(self, text: str) -> list[dict]:
        """Returns [{'text', 'type', 'normalized'}, ...] without duplicates."""
        out, seen = [], set()

        for cid in detect_companies(text, self.companies):
            out.append({"text": self.names[cid], "type": "COMPANY", "normalized": cid})
            seen.add(("COMPANY", cid))

        for ent in self.nlp(text).ents:
            if ent.label_ not in self.keep:
                continue
            clean = ent.text.strip()
            if ent.label_ == "ORG":
                clean = _TRAILING_NOISE.sub("", clean).strip()
                # skip ORGs that are just one of our tracked companies (already added above)
                if detect_companies(clean, self.companies):
                    continue
            key = (ent.label_, clean.lower())
            if clean and key not in seen:
                seen.add(key)
                out.append({"text": clean, "type": ent.label_, "normalized": clean.lower()})
        return out

    def extract_many(self, texts: list[str], batch_size: int = 64) -> list[list[dict]]:
        return [self.extract(t) for t in texts]
