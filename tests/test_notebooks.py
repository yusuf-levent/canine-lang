import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_colab_notebooks_are_valid_json_and_compile():
    notebooks = list((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 2

    for nb_path in notebooks:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert len(data["cells"]) >= 3
        for idx, cell in enumerate(data["cells"]):
            assert cell["cell_type"] in ("markdown", "code")
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                # Replace Colab shell/magic lines with pass (keeping indentation) before syntax check
                py_lines = []
                for line in src.splitlines():
                    stripped = line.lstrip()
                    if stripped.startswith(("!", "%")):
                        indent = line[: len(line) - len(stripped)]
                        py_lines.append(f"{indent}pass")
                    else:
                        py_lines.append(line)
                compile("\n".join(py_lines), f"{nb_path.name}[cell {idx}]", "exec")
