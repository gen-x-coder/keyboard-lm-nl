import itertools
import random

from cli import train_model


def _write(path, n):
    # Lines of different sources, in blocks, like clean.txt.
    lines = [f"web regel {i}" for i in range(n)] + [f"ondertitel {i}" for i in range(n)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return set(lines)


def test_scattered_lines_yields_whole_lines_from_all_over_the_file(tmp_path):
    f = tmp_path / "clean.txt"
    valid = _write(f, 5000)
    got = list(itertools.islice(train_model.scattered_lines(str(f), random.Random(1), run=4), 400))
    assert all(line.endswith("\n") and line[:-1] in valid for line in got)
    # Both blocks show up in a short stretch: the sources are mixed.
    web = sum(line.startswith("web") for line in got)
    assert 100 < web < 300
    # Runs are short: no long stretch of consecutive line numbers.
    assert len({line for line in got}) > 300


def test_scattered_lines_is_deterministic_per_seed(tmp_path):
    f = tmp_path / "clean.txt"
    _write(f, 1000)

    def take(seed):
        return list(itertools.islice(train_model.scattered_lines(str(f), random.Random(seed)), 50))

    assert take(3) == take(3) and take(3) != take(4)


def test_scattered_lines_handles_end_of_file_blank_lines_and_empty_files(tmp_path):
    f = tmp_path / "kort.txt"
    f.write_text("een\n\ntwee\ndrie\n", encoding="utf-8")
    got = list(itertools.islice(train_model.scattered_lines(str(f), random.Random(0)), 30))
    assert set(got) <= {"een\n", "twee\n", "drie\n"} and got
    empty = tmp_path / "leeg.txt"
    empty.write_text("", encoding="utf-8")
    assert list(train_model.scattered_lines(str(empty), random.Random(0))) == []
