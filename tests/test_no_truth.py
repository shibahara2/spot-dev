from pathlib import Path


def test_what_runs_on_the_robot_never_reads_the_truth():
    files = [p for part in ("nav", "vlm", "mission", "screen") for p in Path(part).rglob("*")]
    files = [p for p in files if p.is_file() and "__pycache__" not in p.parts] + [Path("stage2/tour.py"), Path("stage2/instruct.py"), Path("stage3/ride.py")]
    assert len(files) > 10
    for path in files:
        text = path.read_text(errors="ignore")
        assert not any(word in text for word in ("truth", "car_z", "doors", "SimElevator")), path
