import pytest

from keyboard_lm import synthetic


def test_build_prompt_asks_for_n_dutch_sentences_about_the_topic():
    prompt = synthetic.build_prompt("technologie en computers", 7)
    assert "technologie en computers" in prompt
    assert "7" in prompt
    # It must forbid numbering/bullets so parse_response gets clean lines.
    assert "nummering" in prompt


def test_parse_response_strips_numbering_bullets_and_quotes():
    raw = (
        "1. Gisteren een nieuwe laptop gekocht.\n"
        "2) Meteen de nieuwste updates geïnstalleerd.\n"
        "- De batterij houdt het de hele dag vol.\n"
        '"Ik raad dit model iedereen aan."\n'
    )
    assert synthetic.parse_response(raw) == [
        "Gisteren een nieuwe laptop gekocht.",
        "Meteen de nieuwste updates geïnstalleerd.",
        "De batterij houdt het de hele dag vol.",
        "Ik raad dit model iedereen aan.",
    ]


def test_parse_response_drops_blank_and_too_short_lines():
    raw = "Ok.\n   \nDit is een volledige zin.\nTwee woorden\n"
    # min_words default is 3: "Ok." and "Twee woorden" are dropped.
    assert synthetic.parse_response(raw) == ["Dit is een volledige zin."]


def test_generate_calls_client_once_per_topic_and_flattens_parsed_lines():
    prompts: list[str] = []

    def fake_client(prompt: str) -> str:
        prompts.append(prompt)
        return "De eerste zin staat hier.\nDe tweede zin staat ook hier."

    lines = list(synthetic.generate(fake_client, ["sport en vrije tijd", "koken"], per_topic=2))

    assert len(prompts) == 2
    assert "sport en vrije tijd" in prompts[0] and "koken" in prompts[1]
    assert lines == [
        "De eerste zin staat hier.",
        "De tweede zin staat ook hier.",
        "De eerste zin staat hier.",
        "De tweede zin staat ook hier.",
    ]


def test_build_prompt_needs_a_prompt_in_the_profile(monkeypatch):
    import dataclasses

    from keyboard_lm import language

    lang = dataclasses.replace(language.active(), synthetic_prompt="")
    monkeypatch.setattr(language, "_active", lang)
    with pytest.raises(ValueError, match="no \\[synthetic\\] prompt"):
        synthetic.build_prompt("x", 1)
