from keyboard_lm import sources


def test_iter_lines_extracts_stripped_nonempty_lines():
    records = [{"text": "  Eerste zin.  "}, {"text": "Tweede."}]
    assert list(sources.iter_lines(records, "text")) == ["Eerste zin.", "Tweede."]


def test_iter_lines_splits_multiline_records_into_lines():
    records = [{"text": "Alinea een.\n\nAlinea twee.\n"}]
    assert list(sources.iter_lines(records, "text")) == ["Alinea een.", "Alinea twee."]


def test_iter_lines_skips_missing_and_nonstring_fields():
    records = [{"other": "x"}, {"text": None}, {"text": 123}, {"text": "ok"}]
    assert list(sources.iter_lines(records, "text")) == ["ok"]


def test_sources_registry_entries_are_streamable_specs():
    # Every registered source names the field iter_lines will read.
    for key, src in sources.get_sources().items():
        assert src.key == key
        assert src.text_field
        assert src.path or src.urls
        # The spec round-trips through iter_lines using its own declared field
        # (dotted fields like "translation.nl" become nested records).
        record: dict = {}
        node = record
        *parents, leaf = src.text_field.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = "testzin"
        assert list(sources.iter_lines([record], src.text_field)) == ["testzin"]


def test_iter_lines_reads_nested_dotted_fields():
    records = [
        {"translation": {"nl": "Wat is er aan de hand?", "en": "What's going on?"}},
        {"translation": "not a mapping"},
        {"other": {}},
    ]
    assert list(sources.iter_lines(records, "translation.nl")) == ["Wat is er aan de hand?"]


def test_get_field():
    assert sources.get_field({"a": {"b": 1}}, "a.b") == 1
    assert sources.get_field({"a": 1}, "a.b") is None
    assert sources.get_field({}, "a") is None
