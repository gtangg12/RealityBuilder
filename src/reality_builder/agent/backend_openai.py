"""Run the agent loop on the OpenAI Responses API, for comparison runs with models such as GPT-6.3-Astra.

The loop gives the model the executor's tools, converted to function tools. Each request
continues the previous response through previous_response_id, so the conversation and
reasoning state stay on the server and only the new tool outputs are sent. A backend is one
conversation: calling run again continues it with a new user message.
"""

import json
import time
from pathlib import Path

import openai

from reality_builder.agent.agent import ToolExecutor, save_transcript


def response_cost(usage, pricing: dict) -> float:
    """USD for one response; input_tokens includes the cached ones."""
    cached = usage.input_tokens_details.cached_tokens if usage.input_tokens_details else 0
    return ((usage.input_tokens - cached) * pricing.get("input", 0) + cached * pricing.get("cache_read", 0)
            + usage.output_tokens * pricing.get("output", 0)) / 1e6


class OpenAIBackend:
    """Tool loop chained with previous_response_id, so reasoning state stays on the server.

    Used for comparison runs with OpenAI models such as GPT-6.3-Astra. Each request sends
    only the new items (tool outputs); earlier turns are referenced by response ID.

    Attributes:
        config: Agent config (configs/agent/openai_*.yaml): model, reasoning_effort,
            max_output_tokens, max_turns and pricing in USD per million tokens.
        client: OpenAI client.
        previous: ID of the conversation's last response, or None before the first.
    """

    def __init__(self, config: dict):
        self.config = config
        self.client = openai.OpenAI()
        self.previous = None

    def run(self, executor: ToolExecutor, task: str, transcript: Path) -> dict:
        """Run the agent on a task until it finishes, stops or runs out of turns.

        Args:
            executor: Tool executor; it supplies the tools and the system prompt.
            task: Next user message.
            transcript: JSONL file that receives every response and tool call.

        Returns:
            A status (finished, ended, max_turns or the response status) and, when available, the summary.
        """
        tools = [
            {"type": "function", "name": t["name"], "description": t["description"], "parameters": t["input_schema"], "strict": False}
            for t in executor.tools
        ]
        pending = [{"role": "user", "content": task}]
        for _ in range(self.config["max_turns"]):
            start = time.time()
            response = self.client.responses.create(
                model=self.config["model"],
                instructions=executor.system_prompt,
                input=pending,
                tools=tools,
                reasoning={"effort": self.config["reasoning_effort"]},
                max_output_tokens=self.config["max_output_tokens"],
                previous_response_id=self.previous,
                store=True,
            )
            self.previous = response.id
            cost = response_cost(response.usage, self.config["pricing"])
            executor.log_turn(response.model, response.usage.input_tokens, response.usage.output_tokens, cost, time.time() - start)
            save_transcript(transcript, {"role": "assistant", "status": response.status, "model": response.model,
                                         "usage": response.usage.model_dump(), "output": [item.model_dump() for item in response.output]})
            if response.status != "completed":
                return {"status": response.status}

            calls = [item for item in response.output if item.type == "function_call"]
            if not calls:
                return {"status": "ended", "summary": response.output_text}
            pending, images, finished = [], [], None
            for call in calls:
                try:
                    arguments = json.loads(call.arguments)
                except json.JSONDecodeError:
                    # Tell the model its arguments were not valid JSON instead of running the tool.
                    pending.append({"type": "function_call_output", "call_id": call.call_id,
                                    "output": json.dumps({"INVALID_JSON": call.arguments})})
                    continue
                result = executor.execute(call.name, arguments)
                save_transcript(transcript, {"role": "tool", "name": call.name, "input": arguments,
                                             "is_error": result.is_error, "output": result.text[:4000]})
                prefix = "ERROR: " if result.is_error else ""
                pending.append({"type": "function_call_output", "call_id": call.call_id, "output": prefix + (result.text or "(no output)")})
                images += [{"type": "input_image", "image_url": f"data:{media};base64,{data}"} for media, data in result.images]
                if result.finished:
                    finished = result.text
            if finished is not None:
                return {"status": "finished", "summary": finished}
            if images:
                # Function outputs carry text; images from view_image follow as a user message.
                pending.append({"role": "user", "content": [{"type": "input_text", "text": "Images returned by view_image:"}, *images]})
        return {"status": "max_turns"}
