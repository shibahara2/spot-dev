from pathlib import Path


def test_navigation_never_reads_the_truth():
    files = [p for p in Path("nav").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    assert files
    for path in files:
        assert "truth" not in path.read_text(errors="ignore"), path
