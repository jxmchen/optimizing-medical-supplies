"""The committed README and docs agree with the generated results."""

from __future__ import annotations

import re

from medsupply import config

MINUS = chr(0x2212)
README = config.PROJECT_ROOT / "README.md"


def test_readme_figures_exist_in_both_themes() -> None:
    readme = README.read_text()
    used = set(re.findall(r"docs/figures/([\w-]+)\.png", readme))
    stems = {u.removesuffix("-dark") for u in used}
    assert stems, "the README shows no figures"
    for stem in stems:
        for name in (f"{stem}.png", f"{stem}-dark.png"):
            assert name in {f"{u}.png" for u in used}, f"README lacks {name}"
            assert (config.DOCS_DIR / "figures" / name).exists(), name


def test_readme_links_resolve() -> None:
    readme = README.read_text()
    for target in re.findall(r"\]\(((?!https?:)[^)#]+)", readme):
        assert (config.PROJECT_ROOT / target).exists(), target


def test_results_say_they_are_generated() -> None:
    text = (config.DOCS_DIR / "results.md").read_text()
    assert "do not edit by hand" in text
    assert not re.search(r"/Users/|/home/|/private/", text)
    for target in re.findall(r"\]\(((?!https?:)[^)#]+)", text):
        assert (config.DOCS_DIR / target).exists(), target


def _numbers(text: str) -> list[str]:
    """Decimals, percents and numbers with thousands separators."""
    return re.findall(
        r"(?<![\w.,])[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?%?|(?<![\w.,])[-+]?\d+\.\d+%?|(?<![\w.,])\d+%",
        text,
    )


def _value(token: str) -> tuple[float, int]:
    plain = token.replace(",", "").lstrip("+").rstrip("%")
    decimals = len(plain.split(".")[1]) if "." in plain else 0
    value = float(plain) / (100 if token.endswith("%") else 1)
    return value, decimals + (2 if token.endswith("%") else 0)


def test_every_readme_number_is_in_the_results() -> None:
    """Each number in the README prose (not code or alt text) appears in docs/results.md."""
    readme = README.read_text().replace(MINUS, "-")
    readme = re.sub(r"```.*?```|<picture>.*?</picture>", "", readme, flags=re.S)
    generated = (config.DOCS_DIR / "results.md").read_text().replace(MINUS, "-")
    values = [_value(t)[0] for t in _numbers(generated)]
    missing = []
    for token in set(_numbers(readme)):
        value, decimals = _value(token)
        if not any(round(abs(v), decimals) == round(abs(value), decimals) for v in values):
            missing.append(token)
    assert missing == []
