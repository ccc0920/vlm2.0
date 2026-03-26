import io
import json
import re
import traceback
import ast
from contextlib import redirect_stdout
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from vlm2.llm import ChatParams, OpenAICompatibleVLM
from vlm2.tools import ToolRuntime, build_tool_descriptions


SYSTEM_PROMPT_TEMPLATE = """You are an expert multimodal math reasoning agent.
You must solve tasks in iterative Thought/Code steps:
Thought: ...
Code:
```py
# python code
```<end_action>

Rules:
1) Every step must include both Thought and Code.
2) Available tools:
{tool_descriptions}
3) Prefer tool calls to gather reliable observations before concluding.
4) When you are confident, call final_answer("...").
5) Do not import modules; directly use provided tools.
"""

FUNCTION_CALL_SYSTEM_PROMPT = """You are an expert multimodal math reasoning agent.
Use function tools when needed to solve the task.

Rules:
1) Prefer tool calls when they can provide reliable evidence.
2) Use python_calculator for computation.
3) Use visual_qa or image_ocr for image understanding.
4) Use option_matcher when choices are provided and you need an option letter.
5) When you have the final answer, you must call final_answer(answer=...).
6) Keep answers concise and accurate.
"""


@dataclass
class StepRecord:
    step_id: int
    thought: str
    code: str
    observation: str


class ReActMathAgent:
    def __init__(
        self,
        model: OpenAICompatibleVLM,
        chat_params: ChatParams,
        enabled_tools: Dict[str, Any],
        runtime: ToolRuntime,
        max_steps: int = 8,
        verbose: bool = True,
        tool_mode: str = "react_code",
    ):
        self.model = model
        self.chat_params = chat_params
        self.enabled_tools = enabled_tools
        self.runtime = runtime
        self.max_steps = max_steps
        self.verbose = verbose
        self.tool_mode = tool_mode

    @staticmethod
    def _extract_rationale_and_code(text: str) -> tuple[str, str]:
        rationale = text
        code = ""

        thought_match = re.search(r"Thought\s*:\s*(.*?)\nCode\s*:", text, re.DOTALL | re.IGNORECASE)
        if thought_match:
            rationale = thought_match.group(1).strip()

        code_match = re.search(r"```py\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
        if code_match:
            code = code_match.group(1).strip()
        else:
            fallback = text.split("Code:")
            if len(fallback) > 1:
                code = fallback[-1].strip()

        return rationale, code

    def _execute_code(self, code: str) -> str:
        safe_builtins = {
            "print": print,
            "len": len,
            "range": range,
            "str": str,
            "int": int,
            "float": float,
            "list": list,
            "dict": dict,
            "min": min,
            "max": max,
            "sum": sum,
            "abs": abs,
            "round": round,
        }

        globals_env: Dict[str, Any] = {"__builtins__": safe_builtins}
        globals_env.update(self.enabled_tools)

        stdout_buffer = io.StringIO()
        last_expr_value: Any = None
        try:
            with redirect_stdout(stdout_buffer):
                tree = ast.parse(code, mode="exec")
                if tree.body and isinstance(tree.body[-1], ast.Expr):
                    prefix_module = ast.Module(body=tree.body[:-1], type_ignores=[])
                    last_expr_node = ast.Expression(tree.body[-1].value)

                    if prefix_module.body:
                        exec(compile(prefix_module, "<agent_code_prefix>", "exec"), globals_env, globals_env)

                    last_expr_value = eval(compile(last_expr_node, "<agent_code_last_expr>", "eval"), globals_env, globals_env)
                else:
                    exec(code, globals_env, globals_env)
        except Exception:
            err = traceback.format_exc(limit=1)
            return f"Code execution failed:\n{err}"

        output = stdout_buffer.getvalue().strip()
        if not output and last_expr_value is not None:
            output = str(last_expr_value)
        if self.runtime.state.get("final_answer") is not None:
            return output + ("\n" if output else "") + f"Final Answer: {self.runtime.state['final_answer']}"
        return output if output else "No observation."

    @staticmethod
    def _parse_tool_arguments(arguments_text: str) -> Dict[str, Any]:
        if not arguments_text:
            return {}
        try:
            parsed = json.loads(arguments_text)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    def _run_react_code(self, task: str, image_path: Optional[str]) -> Dict[str, Any]:
        self.runtime.state["final_answer"] = None
        tool_desc = build_tool_descriptions(self.enabled_tools)
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(tool_descriptions=tool_desc)
        self.runtime.current_image_path = image_path

        user_task = task
        if image_path:
            user_task += f"\nAttachment: {image_path}"

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Task: {user_task}"},
        ]

        trajectory: List[Dict[str, Any]] = []

        for step_idx in range(self.max_steps):
            llm_output = self.model.chat(
                messages=messages,
                image_paths=[image_path] if image_path else None,
                params=self.chat_params,
            )
            rationale, code = self._extract_rationale_and_code(llm_output)
            observation = self._execute_code(code)

            step = StepRecord(
                step_id=step_idx,
                thought=rationale,
                code=code,
                observation=observation,
            )
            trajectory.append(step.__dict__)

            if self.verbose:
                print(f"[Step {step_idx}] Observation: {observation[:240]}")

            messages.append({"role": "assistant", "content": llm_output})
            messages.append({"role": "user", "content": f"Observation:\n{observation}"})

            if self.runtime.state.get("final_answer") is not None:
                break

        return {
            "final_answer": self.runtime.state.get("final_answer", ""),
            "steps": trajectory,
        }

    def _run_function_call(self, task: str, image_path: Optional[str]) -> Dict[str, Any]:
        self.runtime.state["final_answer"] = None
        self.runtime.current_image_path = image_path

        tools = self.runtime.get_openai_tools(
            enable_visual_qa="visual_qa" in self.enabled_tools,
            enable_calculator="python_calculator" in self.enabled_tools,
            enable_text_reader="inspect_file_as_text" in self.enabled_tools,
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": FUNCTION_CALL_SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {task}"},
        ]

        trajectory: List[Dict[str, Any]] = []
        step_id = 0

        for turn_idx in range(self.max_steps):
            response = self.model.raw_chat_completion(
                messages=messages,
                params=self.chat_params,
                tools=tools,
                tool_choice="auto",
                image_paths=[image_path] if (turn_idx == 0 and image_path) else None,
            )
            msg = response.choices[0].message
            assistant_content = msg.content or ""
            tool_calls = getattr(msg, "tool_calls", None) or []

            if not tool_calls:
                if assistant_content.strip() and self.runtime.state.get("final_answer") is None:
                    self.runtime.state["final_answer"] = assistant_content.strip()
                trajectory.append(
                    StepRecord(
                        step_id=step_id,
                        thought=assistant_content,
                        code="",
                        observation="No tool call.",
                    ).__dict__
                )
                break

            serialized_tool_calls = []
            tool_messages: List[Dict[str, Any]] = []
            for call in tool_calls:
                call_id = getattr(call, "id", "")
                fn = getattr(call, "function", None)
                fn_name = getattr(fn, "name", "") if fn else ""
                fn_args_text = getattr(fn, "arguments", "{}") if fn else "{}"
                fn_args = self._parse_tool_arguments(fn_args_text)
                tool_result = self.runtime.invoke_tool(fn_name, fn_args)

                trajectory.append(
                    StepRecord(
                        step_id=step_id,
                        thought=assistant_content,
                        code=f"{fn_name}({fn_args_text})",
                        observation=tool_result,
                    ).__dict__
                )
                step_id += 1

                serialized_tool_calls.append(
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": fn_args_text,
                        },
                    }
                )
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": fn_name,
                        "content": tool_result,
                    }
                )

                if self.verbose:
                    preview = tool_result[:240] if isinstance(tool_result, str) else str(tool_result)[:240]
                    print(f"[Step {step_id - 1}] Observation: {preview}")

            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_content,
                    "tool_calls": serialized_tool_calls,
                }
            )
            messages.extend(tool_messages)

            if self.runtime.state.get("final_answer") is not None:
                break

        return {
            "final_answer": self.runtime.state.get("final_answer", ""),
            "steps": trajectory,
        }

    def run(self, task: str, image_path: Optional[str]) -> Dict[str, Any]:
        if self.tool_mode == "function_call":
            return self._run_function_call(task=task, image_path=image_path)
        return self._run_react_code(task=task, image_path=image_path)
