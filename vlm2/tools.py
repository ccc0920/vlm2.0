import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import sympy as sp

from vlm2.llm import ChatParams, OpenAICompatibleVLM


class ToolRuntime:
    def __init__(self, model: OpenAICompatibleVLM, chat_params: ChatParams):
        self.model = model
        self.chat_params = chat_params
        self.state: Dict[str, Any] = {"final_answer": None}
        self.current_image_path: Optional[str] = None

    def final_answer(self, answer: Any) -> Any:
        self.state["final_answer"] = str(answer)
        return answer

    def python_calculator(self, expression: str) -> str:
        expr = sp.sympify(expression)
        return str(sp.N(expr))

    @staticmethod
    def _normalize_text(text: str) -> str:
        return re.sub(r"\s+", " ", str(text).strip().lower())

    @staticmethod
    def _parse_choices(choices_text: str) -> Dict[str, str]:
        matches = re.findall(r"\(([A-Z])\)\s*([^\n]+)", str(choices_text), flags=re.IGNORECASE)
        parsed: Dict[str, str] = {}
        for letter, content in matches:
            parsed[letter.upper()] = content.strip()
        return parsed

    def option_matcher(self, answer: str, choices_text: str) -> str:
        """Map a free-form answer to option letter (A/B/...) using exact and fuzzy text match."""
        answer_norm = self._normalize_text(answer)
        if not answer_norm:
            return ""

        direct_letter = re.findall(r"\b([A-F])\b", answer.upper())
        if direct_letter:
            return direct_letter[-1]

        choices = self._parse_choices(choices_text)
        if not choices:
            return ""

        for letter, content in choices.items():
            if self._normalize_text(content) == answer_norm:
                return letter

        best_letter = ""
        best_score = 0.0
        for letter, content in choices.items():
            score = SequenceMatcher(None, answer_norm, self._normalize_text(content)).ratio()
            if score > best_score:
                best_score = score
                best_letter = letter

        return best_letter if best_score >= 0.72 else ""

    def image_ocr(self, image_path: Optional[str] = None) -> str:
        image_path = image_path or self.current_image_path
        if not image_path:
            return "No image path provided for image_ocr."
        prompt = (
            "Extract all visible text from the image as faithfully as possible. "
            "Keep numbers, symbols, units, and option labels exactly when possible."
        )
        return self.model.chat(
            [{"role": "user", "content": prompt}],
            image_paths=[image_path],
            params=self.chat_params,
        )

    def unit_converter(self, value: float, from_unit: str, to_unit: str) -> str:
        unit_to_base = {
            "m": 1.0,
            "meter": 1.0,
            "meters": 1.0,
            "cm": 0.01,
            "centimeter": 0.01,
            "centimeters": 0.01,
            "mm": 0.001,
            "millimeter": 0.001,
            "millimeters": 0.001,
            "km": 1000.0,
            "kilometer": 1000.0,
            "kilometers": 1000.0,
            "in": 0.0254,
            "inch": 0.0254,
            "inches": 0.0254,
            "ft": 0.3048,
            "foot": 0.3048,
            "feet": 0.3048,
            "yd": 0.9144,
            "yard": 0.9144,
            "yards": 0.9144,
            "mi": 1609.344,
            "mile": 1609.344,
            "miles": 1609.344,
        }
        f = self._normalize_text(from_unit)
        t = self._normalize_text(to_unit)
        if f not in unit_to_base or t not in unit_to_base:
            return f"Unsupported unit conversion: {from_unit} -> {to_unit}"
        base_value = float(value) * unit_to_base[f]
        converted = base_value / unit_to_base[t]
        return str(converted)

    def inspect_file_as_text(self, file_path: str, question: Optional[str] = None) -> str:
        path = Path(file_path)
        if not path.exists():
            return f"File not found: {file_path}"

        text = path.read_text(encoding="utf-8", errors="ignore")[:20000]
        if not question:
            return text

        prompt = (
            "You are reading a file content. Answer the question based only on the file.\n"
            f"Question: {question}\n\n"
            f"File Content:\n{text}"
        )
        return self.model.chat([{"role": "user", "content": prompt}], params=self.chat_params)

    def visual_qa(self, question: str, image_path: Optional[str] = None) -> str:
        image_path = image_path or self.current_image_path
        if not image_path:
            return "No image path provided for visual_qa."
        prompt = (
            "You are a precise vision math assistant. "
            "Answer based only on the image and question.\n"
            f"Question: {question}"
        )
        return self.model.chat(
            [{"role": "user", "content": prompt}],
            image_paths=[image_path],
            params=self.chat_params,
        )

    def get_callable_tools(self, enable_visual_qa: bool, enable_calculator: bool, enable_text_reader: bool) -> Dict[str, Callable]:
        tools: Dict[str, Callable] = {"final_answer": self.final_answer}
        if enable_visual_qa:
            tools["visual_qa"] = self.visual_qa
            tools["image_ocr"] = self.image_ocr
        if enable_calculator:
            tools["python_calculator"] = self.python_calculator
            tools["unit_converter"] = self.unit_converter
        if enable_text_reader:
            tools["inspect_file_as_text"] = self.inspect_file_as_text
        tools["option_matcher"] = self.option_matcher
        return tools

    def get_openai_tools(self, enable_visual_qa: bool, enable_calculator: bool, enable_text_reader: bool):
        tools = []
        if enable_visual_qa:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "visual_qa",
                        "description": "对图像进行视觉问答。",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "question": {"type": "string"},
                                "image_path": {"type": "string"},
                            },
                            "required": ["question"],
                        },
                    },
                }
            )
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "image_ocr",
                        "description": "Extract visible text from image for OCR-like reading.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "image_path": {"type": "string"},
                            },
                            "required": [],
                        },
                    },
                }
            )
        if enable_calculator:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "python_calculator",
                        "description": "计算数学表达式，返回数值字符串。",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "expression": {"type": "string"},
                            },
                            "required": ["expression"],
                        },
                    },
                }
            )
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "unit_converter",
                        "description": "Convert numeric values across common length units.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "value": {"type": "number"},
                                "from_unit": {"type": "string"},
                                "to_unit": {"type": "string"},
                            },
                            "required": ["value", "from_unit", "to_unit"],
                        },
                    },
                }
            )
        if enable_text_reader:
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "inspect_file_as_text",
                        "description": "读取文本文件并回答问题。",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {"type": "string"},
                                "question": {"type": "string"},
                            },
                            "required": ["file_path"],
                        },
                    },
                }
            )

        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "option_matcher",
                    "description": "Map a free-form answer to option letter using question choices text.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {"type": "string"},
                            "choices_text": {"type": "string"},
                        },
                        "required": ["answer", "choices_text"],
                    },
                },
            }
        )

        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "final_answer",
                    "description": "提交最终答案并结束。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "answer": {"type": "string"},
                        },
                        "required": ["answer"],
                    },
                },
            }
        )
        return tools

    def invoke_tool(self, name: str, arguments: Dict[str, Any]) -> str:
        callable_tools = self.get_callable_tools(True, True, True)
        if name not in callable_tools:
            return f"Unknown tool: {name}"
        try:
            result = callable_tools[name](**arguments)
            return str(result)
        except Exception as exc:
            return f"Tool {name} execution failed: {exc}"


def build_tool_descriptions(enabled_tools: Dict[str, Callable]) -> str:
    desc = []
    if "visual_qa" in enabled_tools:
        desc.append("- visual_qa(question: str, image_path: str) -> str: 对图片做视觉问答")
    if "image_ocr" in enabled_tools:
        desc.append("- image_ocr(image_path: Optional[str]) -> str: 提取图片中的可见文本（OCR风格）")
    if "python_calculator" in enabled_tools:
        desc.append("- python_calculator(expression: str) -> str: 计算数学表达式")
    if "unit_converter" in enabled_tools:
        desc.append("- unit_converter(value: float, from_unit: str, to_unit: str) -> str: 常见长度单位转换")
    if "inspect_file_as_text" in enabled_tools:
        desc.append("- inspect_file_as_text(file_path: str, question: Optional[str]) -> str: 读取文本文件")
    if "option_matcher" in enabled_tools:
        desc.append("- option_matcher(answer: str, choices_text: str) -> str: 将自由文本答案映射为选项字母")
    desc.append("- final_answer(answer: Any) -> Any: 提交最终答案")
    return "\n".join(desc)
