from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class ModelConfig:
    backend: str
    model_name: str
    base_url: str
    api_key: str
    temperature: float
    max_new_tokens: int


@dataclass
class RoleModelConfig:
    model_name: str
    base_url: str
    api_key: str
    temperature: float
    max_new_tokens: int


@dataclass
class AgentConfig:
    max_steps: int
    verbose: bool
    tool_mode: str = "react_code"


@dataclass
class ToolsConfig:
    enable_visual_qa: bool
    enable_calculator: bool
    enable_text_reader: bool


@dataclass
class RunConfig:
    save_trajectories: bool


@dataclass
class AppConfig:
    model: ModelConfig
    caption_model: RoleModelConfig
    planner_model: RoleModelConfig
    agent: AgentConfig
    tools: ToolsConfig
    run: RunConfig


def load_config(path: str | Path) -> AppConfig:
    with open(path, "r", encoding="utf-8") as file:
        raw: Dict[str, Any] = yaml.safe_load(file)

    return AppConfig(
        model=ModelConfig(**raw["model"]),
        caption_model=RoleModelConfig(**raw["caption_model"]),
        planner_model=RoleModelConfig(**raw["planner_model"]),
        agent=AgentConfig(**raw["agent"]),
        tools=ToolsConfig(**raw["tools"]),
        run=RunConfig(**raw["run"]),
    )
