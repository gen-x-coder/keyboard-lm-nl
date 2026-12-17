from keyboard_lm import cleaning


def test_split_long_keeps_short_text_whole():
    assert cleaning.split_long("een korte zin.") == ["een korte zin."]


def test_split_long_groups_whole_sentences_under_the_limit():
    s1 = "Dit is de eerste zin."
    s2 = "Daarna komt een tweede zin."
    s3 = "En ten slotte nog een derde."
    groups = cleaning.split_long(f"{s1} {s2} {s3}", max_words=11)
    assert groups == [f"{s1} {s2}", s3]


def test_split_long_recognises_accented_capitals():
    text = "Het gaat goed. Één ding nog. Łódź is mooi."
    assert cleaning.split_long(text, max_words=3) == [
        "Het gaat goed.",
        "Één ding nog.",
        "Łódź is mooi.",
    ]


def test_clean_lines_rescues_sentences_from_a_long_paragraph():
    sentence = "Ik heb een paar goede ideeën voor het weekend."
    paragraph = " ".join([sentence] * 12)  # 108 words: too long as one line
    out = cleaning.clean_lines(paragraph)
    assert out and all(len(line.split()) <= cleaning.MAX_WORDS for line in out)
    assert " ".join(out) == paragraph


def test_clean_lines_drops_junk_and_empty():
    assert cleaning.clean_lines("   ") == []
    assert cleaning.clean_lines("the quick brown fox jumps") == []
