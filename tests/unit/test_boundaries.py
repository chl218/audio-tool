"""The tools stay independent: files on disk are the only hand-off between them."""

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "src" / "audio_tool"
TOOLS = ("transcribe", "translate", "decompose_audio", "decompose_speakers", "decompose_video")


def _imported(node: ast.AST) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if isinstance(node, ast.ImportFrom):
        assert node.level == 0, "use absolute imports, so this check can read them"
        return [node.module or ""] + [f"{node.module}.{alias.name}" for alias in node.names]
    return []


def forbidden_imports(root: Path = ROOT) -> list[str]:
    """Imports of a tool from common or from another tool, also inside functions."""
    found = []
    for folder in ("common", *TOOLS):
        others = [f"audio_tool.{t}" for t in TOOLS if t != folder]
        others += [f"audio_tool.{m}" for m in ("cli", "evaluate", "pipeline")]
        files = sorted((root / folder).rglob("*.py"))
        assert files, f"no code in {folder}"
        for file in files:
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
                for name in _imported(node):
                    if any(name == o or name.startswith(o + ".") for o in others):
                        found.append(f"{file.relative_to(root).as_posix()}:{node.lineno} imports {name}")
    return found


def test_tools_do_not_import_each_other():
    assert forbidden_imports() == []


def test_the_check_sees_imports_inside_functions(tmp_path):
    for folder in ("common", *TOOLS):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "a.py").write_text("", encoding="utf-8")
    (tmp_path / "common" / "a.py").write_text("def f():\n    from audio_tool import translate\n", encoding="utf-8")
    assert forbidden_imports(tmp_path) == ["common/a.py:2 imports audio_tool.translate"]


def test_translate_loads_no_audio_libraries():
    code = (
        "import importlib, pkgutil, sys, audio_tool.translate as t\n"
        "names = [m.name for m in pkgutil.walk_packages(t.__path__, 'audio_tool.translate.')]\n"
        "assert names\n"
        "[importlib.import_module(n) for n in names]\n"
        "print([m for m in ('torch', 'faster_whisper', 'stable_whisper', 'demucs') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "[]"
