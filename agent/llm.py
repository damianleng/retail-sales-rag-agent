"""Claude chat model for LangChain (langchain-anthropic -> official Anthropic SDK).

Cost policy: Claude Haiku 5.5 only (the cheapest current model), with effort as the
token lever: "medium" (Haiku's default) for the multi-step agent, "low" for single calls.

Current-API notes (checked against the docs, Dec 2026):
  * No temperature/top_p: current API versions reject sampling parameters (400), so
    run-to-run variance is measured (3 runs per config) instead of pinned.
  * Thinking is adaptive and on by default; depth is set with output_config.effort.
  * Forced tool_choice ("any"/"tool") is rejected on current models; the agent uses "auto".
"""

from langchain_anthropic import ChatAnthropic

from config import settings


def make_llm(effort: str | None = None) -> ChatAnthropic:
    return ChatAnthropic(
        model=settings.claude_model,
        max_tokens=settings.claude_max_tokens,
        max_retries=2,  # the SDK retries 429/5xx itself
        output_config={"effort": effort or settings.claude_effort},
    )


def make_simple_llm() -> ChatAnthropic:
    """For single calls with no tool loop (plain baseline, writing up a SQL result)."""
    return make_llm(effort=settings.claude_effort_simple)
