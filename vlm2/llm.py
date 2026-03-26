import base64
import mimetypes
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from openai import OpenAI


@dataclass
class ChatParams:
    temperature: float = 0.2
    max_new_tokens: int = 768


class OpenAICompatibleVLM:
    def __init__(self, model_name: str, base_url: str, api_key: str = "EMPTY"):
        if not base_url:
            raise ValueError("base_url is required for local vLLM backend")
        self.model_name = model_name
        self.client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url)

    @staticmethod
    def _encode_image(image_path: str) -> str:
        with open(image_path, "rb") as file:
            return base64.b64encode(file.read()).decode("utf-8")

    @staticmethod
    def _mime_type(image_path: str) -> str:
        mt, _ = mimetypes.guess_type(image_path)
        return mt or "image/jpeg"

    def chat(
        self,
        messages: List[Dict[str, Any]],
        image_paths: Optional[List[str]] = None,
        params: Optional[ChatParams] = None,
    ) -> str:
        params = params or ChatParams()
        payload_messages = messages.copy()

        if image_paths:
            last_user_idx = None
            for idx in range(len(payload_messages) - 1, -1, -1):
                if payload_messages[idx].get("role") == "user":
                    last_user_idx = idx
                    break
            if last_user_idx is None:
                raise ValueError("No user message found to attach images.")

            original_text = payload_messages[last_user_idx]["content"]
            if not isinstance(original_text, str):
                raise ValueError("User message content must be text.")

            content = [{"type": "text", "text": original_text}]
            for image_path in image_paths:
                b64 = self._encode_image(image_path)
                mime = self._mime_type(image_path)
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{b64}"},
                    }
                )
            payload_messages[last_user_idx] = {
                "role": "user",
                "content": content,
            }

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=payload_messages,
            temperature=params.temperature,
            max_tokens=params.max_new_tokens,
        )
        return response.choices[0].message.content or ""

    def raw_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        params: Optional[ChatParams] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        image_paths: Optional[List[str]] = None,
    ):
        params = params or ChatParams()
        payload_messages = messages.copy()

        if image_paths:
            last_user_idx = None
            for idx in range(len(payload_messages) - 1, -1, -1):
                if payload_messages[idx].get("role") == "user":
                    last_user_idx = idx
                    break
            if last_user_idx is None:
                raise ValueError("No user message found to attach images.")

            original_text = payload_messages[last_user_idx]["content"]
            if isinstance(original_text, str):
                content = [{"type": "text", "text": original_text}]
                for image_path in image_paths:
                    b64 = self._encode_image(image_path)
                    mime = self._mime_type(image_path)
                    content.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{b64}"},
                        }
                    )
                payload_messages[last_user_idx] = {
                    "role": "user",
                    "content": content,
                }

        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": payload_messages,
            "temperature": params.temperature,
            "max_tokens": params.max_new_tokens,
        }
        if tools is not None:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
        return self.client.chat.completions.create(**kwargs)
