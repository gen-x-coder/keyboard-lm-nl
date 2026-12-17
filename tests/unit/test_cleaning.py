from keyboard_lm import cleaning

# ── normalize ─────────────────────────────────────────────────────────────────


def test_normalize_collapses_whitespace_and_strips():
    assert cleaning.normalize("  hallo   wereld  ") == "hallo wereld"


def test_normalize_removes_urls_and_emails():
    assert cleaning.normalize("kijk http://x.com/y nu") == "kijk nu"
    assert cleaning.normalize("mail a.b@c.com hier") == "mail hier"
    assert cleaning.normalize("www.example.org einde") == "einde"


def test_normalize_strips_control_characters():
    assert cleaning.normalize("a\x00b\x07c") == "abc"


def test_normalize_normalizes_quotes_and_dashes():
    assert cleaning.normalize("„hoi” — ja…") == '"hoi" - ja...'
    assert cleaning.normalize("zo’n auto’s") == "zo'n auto's"


# ── clean_line: the keep path ─────────────────────────────────────────────────


def test_clean_line_keeps_and_expands_abbreviations():
    assert cleaning.clean_line("Dat is bijv. een kleine kat") == (
        "Dat is bijvoorbeeld een kleine kat"
    )


def test_clean_line_keeps_dutch_accents():
    line = "Ik heb een paar goede ideeën voor België"
    assert cleaning.clean_line(line) == line


# ── clean_line: every drop branch ─────────────────────────────────────────────


def test_clean_line_drops_empty_after_normalize():
    assert cleaning.clean_line("   ") is None
    assert cleaning.clean_line("http://only.example.com") is None


def test_clean_line_drops_foreign_script():
    assert cleaning.clean_line("Привет dit is een kat") is None


def test_clean_line_drops_non_dutch_latin():
    assert cleaning.clean_line("Das ist mein größer Hund hier") is None


def test_clean_line_drops_too_few_words():
    assert cleaning.clean_line("kleine kat") is None


def test_clean_line_drops_too_many_words():
    assert cleaning.clean_line(" ".join(["het"] * (cleaning.MAX_WORDS + 1))) is None


def test_clean_line_drops_high_digit_ratio():
    assert cleaning.clean_line("ik heb 123456789 katten") is None


def test_clean_line_drops_all_caps():
    assert cleaning.clean_line("DIT IS EEN GROTE AANBIEDING") is None


def test_clean_line_drops_non_dutch_english():
    assert cleaning.clean_line("the quick brown fox jumps") is None


def test_clean_line_handles_letterless_line_without_error():
    # no letters -> caps guard must not divide by zero -> dropped as non-Dutch.
    assert cleaning.clean_line(". . . .") is None


def test_clean_line_drops_junk_without_spaces():
    junk = "Dit is het " + "x" * 700
    assert cleaning.clean_line(junk) is None
