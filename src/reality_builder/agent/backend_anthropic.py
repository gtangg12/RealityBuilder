"""Run the agent loop on the Claude API.

The loop uses the Messages API with the executor's tools and system prompt, and streams
every turn. After each turn, it runs the tools that the model asked for and sends all of
their results back in one message. The loop ends when the model finishes on its own, calls
the finish tool, stops for another reason, or reaches the turn limit. A backend is one
conversation: calling run again continues it with a new user message.
"""

import time
from pathlib import Path

import anthropic

from reality_builder.agent.agent import ToolExecutor, save_transcript
from reality_builder.agent.agent_utils import total_input_tokens, usage_cost

# Server-side refusal fallback and server-side compaction.
BETAS = ["server-side-fallback-2026-07-01", "compact-2026-01-12"]


def tool_result_block(tool_use_id: str, result) -> dict:
    """tool_result content block for a ToolResult: its text, then its images."""
    content = [{"type": "text", "text": result.text or "(no output)"}]
    content += [{"type": "image", "source": {"type": "base64", "media_type": media, "data": data}} for media, data in result.images]
    return {"type": "tool_result", "tool_use_id": tool_use_id, "content": content, "is_error": result.is_error}


class AnthropicBackend:
    """Manual tool loop: stream each turn, run the requested tools, send all results back together.

    The conversation is append-only (thinking and compaction blocks are passed back unchanged), so
    prompt caching and server-side compaction keep long sessions affordable. Refused turns are
    retried server-side on a fallback model (`fallbacks="default"`).

        task ──> stream turn ──stop_reason──> end_turn         return the final text
                     ^             │          pause_turn       stream the next turn
                     │             │          tool_use         run every tool_use block
                     │             │          anything else    stop (no tool runs)
                     │             v
                     └──── one user message with every tool_result

    The run also ends when a tool call is finish, or after max_turns.

    Attributes:
        config: Agent config (configs/agent/claude_api_*.yaml): model, effort, max_tokens,
            max_turns and pricing in USD per million tokens.
        client: Claude API client.
        messages: The conversation so far.
    """

    def __init__(self, config: dict):
        self.config = config
        self.client = anthropic.Anthropic()
        self.messages = []

    def run(self, executor: ToolExecutor, task: str, transcript: Path, max_stream_retries: int = 2) -> dict:
        """Run the agent on a task until it finishes, stops or runs out of turns.

        Args:
            executor: Tool executor; it supplies the tools and the system prompt.
            task: Next user message.
            transcript: JSONL file that receives every response and tool call.
            max_stream_retries: Consecutive turns to re-issue when streamed tool input
                cannot be parsed.

        Returns:
            A status (finished, ended, max_turns or the stop reason) and, when available, the summary.
        """
        messages = self.messages
        messages.append({"role": "user", "content": task})
        retries = 0
        for _ in range(self.config["max_turns"]):
            start = time.time()
            try:
                response = self.stream_turn(executor, messages)
            except ValueError:
                # Eagerly streamed tool input the SDK cannot parse: there is no tool_use block to
                # answer, so re-issue the turn.
                retries += 1
                if retries > max_stream_retries:
                    raise
                continue
            retries = 0
            usage = response.usage.model_dump()
            cost = usage_cost(usage, self.config["pricing"])
            executor.log_turn(response.model, total_input_tokens(usage), usage["output_tokens"], cost, time.time() - start)
            save_transcript(transcript, {"role": "assistant", "stop_reason": response.stop_reason, "model": response.model,
                                         "usage": usage, "content": [block.model_dump() for block in response.content]})
            messages.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn":
                return {"status": "ended", "summary": "".join(b.text for b in response.content if b.type == "text")}
            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use":
                # max_tokens, refusal and schema failures can cut a tool call off: run none of it.
                return {"status": response.stop_reason}

            results, finished = [], None
            for block in (b for b in response.content if b.type == "tool_use"):
                result = executor.execute(block.name, block.input)
                save_transcript(transcript, {"role": "tool", "name": block.name, "input": block.input,
                                             "is_error": result.is_error, "output": result.text[:4000]})
                results.append(tool_result_block(block.id, result))
                if result.finished:
                    finished = result.text
            messages.append({"role": "user", "content": results})
            if finished is not None:
                return {"status": "finished", "summary": finished}
        return {"status": "max_turns"}

    def stream_turn(self, executor: ToolExecutor, messages: list[dict]):
        """Stream one model turn, with eager input streaming on every tool, and return the complete message."""
        with self.client.beta.messages.stream(
            model=self.config["model"],
            max_tokens=self.config["max_tokens"],
            system=executor.system_prompt,
            messages=messages,
            tools=[{**tool, "eager_input_streaming": True} for tool in executor.tools],
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.config["effort"]},
            betas=BETAS,
            fallbacks="default",
            context_management={"edits": [{"type": "compact_20260112"}]},
            cache_control={"type": "ephemeral"},
        ) as stream:
            return stream.get_final_message()
