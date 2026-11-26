"""YAML 配置读取模块。"""

from pathlib import Path
from typing import Any

import yaml

from utils.path_tool import get_abs_path


def _load_yaml(relative_path: str) -> dict[str, Any]:
    """读取 YAML 文件并确认顶层内容是字典。"""
    config_path = Path(get_abs_path(relative_path))
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"配置文件顶层必须是字典：{config_path}")
    return config


rag_config = _load_yaml("config/rag.yml")
chroma_config = _load_yaml("config/chroma.yml")
prompts_config = _load_yaml("config/prompts.yml")
agent_config = _load_yaml("config/agent.yml")
