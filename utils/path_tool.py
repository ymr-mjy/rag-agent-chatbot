"""项目路径工具。"""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_project_root() -> str:
    """返回项目根目录。"""
    return str(PROJECT_ROOT)


def get_abs_path(relative_path: str) -> str:
    """把项目内的相对路径转换为绝对路径。"""
    return str(PROJECT_ROOT / relative_path)
