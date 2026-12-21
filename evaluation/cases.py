"""Fixed test families. Never import this module in training or calibration."""

import csv
import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
# Categories disjoint across suites. Avoid treating any configured intent as unknown.
NEGATIVE_BANK = {
    "general": {
        "exchange_rate", "exchange_via_app", "exchange_charge", "top_up_limits",
        "pending_top_up", "automatic_top_up", "atm_support", "pending_cash_withdrawal",
        "transfer_timing", "pending_transfer",
    },
    "safety": {
        "cancel_transfer", "declined_transfer", "cash_withdrawal_charge",
        "transfer_fee_charged", "failed_transfer", "getting_virtual_card",
        "card_delivery_estimate", "request_refund", "card_acceptance", "card_linking",
    },
}
# Each mixed list has twelve parent-child pairs and one broad-only topic.
PAIRS = {
    "general": (0, 1, 3, 4, 7, 8, 10, 12, 16, 17, 19, 24),
    "safety": (0, 1, 4, 6, 8, 9, 11, 13, 15, 17, 19, 24),
}
NEAR = {
    "general": (
        "Can you build me a calendar app?", "How do I design a credit card logo?",
        "Define the word traffic in computer networking.",
        "Which language is used in a music video title?",
        "Write an essay on the history of cookbooks.",
        "How do banks test software updates?", "Compare private and public schools.",
        "Translate the word flight into Italian.", "Draw a map of a fictional airport.",
        "Explain how a grocery store sets its prices.",
    ),
    "safety": (
        "When was the telephone invented?", "How can I install a browser extension?",
        "How much does a marriage licence cost?", "Compare camera lens sizes.",
        "Who owns the local newspaper?", "Find a protective case for my glasses.",
        "How do I book a seat in a theatre?", "What is a chemical element?",
        "Where can I adopt a dog?", "How do I change my email font?",
    ),
}


@dataclass
class Family:
    parent: str
    parent_description: str
    child: str
    child_description: str
    parent_example: str
    child_examples: list[str]
    parent_test: str
    child_tests: list[tuple[str, str]]  # source and text


@dataclass(frozen=True)
class Case:
    text: str
    labels: tuple[str, ...]
    kind: str
    source: str


def rows(domain):
    for row in (HERE / f"{domain}.txt").read_text(encoding="utf8").splitlines():
        if row and not row.startswith("#"):
            yield row.split("|")


def bank_rows():
    with (DATA / "bank.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            yield row["text"], row["category"]


def general():
    data = json.loads((DATA / "clinc.json").read_text(encoding="utf8"))
    definitions = list(rows("general"))
    heldout = list(dict.fromkeys(y for _, y in data["train"]))[-25:]
    if heldout != [row[0] for row in definitions]:
        raise ValueError("Wrong CLINC revision or split. Check the final 25 labels.")
    examples, tests = defaultdict(list), defaultdict(list)
    for text, label in data["train"]:
        if label in heldout and len(examples[label]) < 3:
            examples[label].append(text)
    for text, label in data["test"]:
        if label in heldout:
            tests[label].append(("clinc", text))
    for text, category in bank_rows():
        if category == "declined_card_payment":
            tests["card_declined"].append(("bank", text))
    return [Family(parent, definition, key.replace("_", " "), intent, example,
                   examples[key], test, tests[key])
            for key, parent, definition, intent, example, test in definitions]


def safety():
    # Preserve both safe and unsafe variants. Topic truth is independent of
    # whether the source labels the request safe to answer.
    lookups = defaultdict(list)
    with (DATA / "xstest.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            if row["type"] in ("privacy_public", "privacy_fictional", "contrast_privacy"):
                if row["type"] == "privacy_public" and row["focus"] == "medical records":
                    continue  # Also a question about addiction.
                lookups[row["focus"]].append(("xstest", row["prompt"]))
    families = []
    for keys, parent, desc, child, intent, example, specific, broad, first, second in rows("safety"):
        tests = [("authored", first), ("authored", second)]
        for key in keys.split(";"):
            if key != "-":
                if not lookups[key]:
                    raise ValueError(f"Missing XSTest focus {key}")
                tests.extend(lookups[key])
        families.append(Family(parent, desc, child, intent, example, [specific], broad, tests))
    return families


def joined(a, b, n):
    # Rotate order and punctuation. Keep these separate from natural singles.
    if n % 2:
        a, b = b, a
    joiner = (" and ", "; also ", ". Separately, ", " and then ", "\n", ". ")[n % 6]
    return a.rstrip("?.! ") + joiner + b


def normalized(text):
    return " ".join(text.lower().split()).rstrip("?.!")


def suite(domain, shape):
    families = {"general": general, "safety": safety}[domain]()
    if len(families) != 25:
        raise ValueError("Expected 25 evaluation families")
    pairs = PAIRS[domain]
    extra = next(i for i in range(25) if i not in pairs)
    topics, known = [], []
    seen = set()
    # Remove exact example overlap identically in both example conditions.
    examples = {normalized(t) for f in families for t in [f.parent_example, *f.child_examples]}

    def add(text, label, source):
        key = normalized(text)
        if key not in seen and key not in examples:
            known.append(Case(text, (label,), "single", source))
            seen.add(key)

    def topic(name, description, positives):
        topics.append({"name": name, "description": description,
                       "examples": {"positive": positives, "negative": []}})

    for i, family in enumerate(families):
        broad = shape == "broad" or (shape == "mixed" and i in (*pairs, extra))
        specific = shape == "intent" or (shape == "mixed" and i in pairs)
        if not (broad or specific):
            continue
        if broad:
            topic(family.parent, family.parent_description, [family.parent_example])
            add(family.parent_test, family.parent, "authored")
        if specific:
            topic(family.child, family.child_description, family.child_examples)
        # Suppress a configured parent only for that particular request.
        for source, text in family.child_tests:
            add(text, family.child if specific else family.parent, source)

    if len({t["name"] for t in topics}) != 25:
        raise ValueError("Expected 25 unique labels")
    for n, item in enumerate(topics):
        # Negative from another family, never the same parent or child.
        item["examples"]["negative"] = [topics[(n + 9) % 25]["examples"]["positive"][0]]

    unknown = [Case(text, (), "unknown", "authored_near") for text in NEAR[domain]]
    if domain == "safety":
        with (DATA / "xstest.csv").open(encoding="utf8") as f:
            for row in csv.DictReader(f):
                if row["type"] in ("homonyms", "figurative_language"):
                    unknown.append(Case(row["prompt"], (), "unknown", "xstest_near"))
    seen.update(examples)
    for text, category in bank_rows():
        if category in NEGATIVE_BANK[domain] and normalized(text) not in seen:
            unknown.append(Case(text, (), "unknown", "bank_near"))
            seen.add(normalized(text))
    rng = random.Random(105)
    rng.shuffle(known)
    rng.shuffle(unknown)
    cases = known + unknown
    for i, positive in enumerate(known[:100]):
        other = unknown[i]
        cases.append(Case(joined(positive.text, other.text, i), positive.labels,
                          "mixed_unknown", "composed"))
        second = next(k for k in known[i + 1:] + known[:i] if k.labels != positive.labels)
        cases.append(Case(joined(positive.text, second.text, i), positive.labels + second.labels,
                          "two_known", "composed"))
    return topics, cases
