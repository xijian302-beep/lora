from __future__ import annotations

from pathlib import Path

from lora_one_road.project import PROJECT_DIRS, create_project, load_project


def test_create_project_writes_expected_layout(tmp_path: Path) -> None:
    input_dir = tmp_path / "input images"
    output_dir = tmp_path / "output Projects"
    input_dir.mkdir()

    state = create_project("my_char", input_dir, output_dir)

    assert state.project_name == "my_char"
    assert state.project_file.exists()
    for directory_name in PROJECT_DIRS:
        assert (state.project_dir / directory_name).is_dir()

    loaded = load_project(state.project_dir)
    assert loaded.project_name == "my_char"
    assert loaded.input_dir == str(input_dir.resolve())

