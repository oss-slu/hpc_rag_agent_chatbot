"""The question-answering agent.

Retrieval tools arrive in a later PR. For now the agent is wired up with
no tools so the API, tests and deployment can be built around it.
"""

from collections.abc import Sequence

from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool

from slu_hpc_rag.config import Settings

SYSTEM_PROMPT = """\
You help researchers at Saint Louis University use the university's \
high-performance computing cluster.

Rules:
- Answer only from the documentation you are given through your tools.
- Cite the documentation URL for every factual claim.
- If the documentation does not answer the question, say so plainly and \
suggest contacting SLU Research Computing. Never guess partition names, \
limits, paths or commands.
"""


def build_model(settings: Settings) -> BaseChatModel:
    """The chat model.

    Development uses the team's gateway. It and any other OpenAI-compatible
    server use ``openai:<model>``; Claude uses Anthropic's API
    (``anthropic:<model>``).
    """
    if settings.chat_model.startswith("anthropic:") and settings.llm_base_url:
        # The Anthropic client would send the Anthropic key to that server.
        raise ValueError("LLM_BASE_URL is only for openai: models; unset it to use Claude.")
    if settings.chat_model.startswith("openai:") and not settings.llm_base_url:
        # Without a URL the OpenAI client falls back to api.openai.com.
        raise ValueError("Set LLM_BASE_URL for openai: models (the gateway or vLLM URL).")
    options: dict = {"base_url": settings.llm_base_url or None}
    if settings.temperature is not None:
        options["temperature"] = settings.temperature
    # Settings read .env, but the model clients only look at the real
    # environment, so a key that lives in .env has to be passed explicitly.
    if settings.chat_model.startswith("anthropic:"):
        if settings.anthropic_api_key:
            options["api_key"] = settings.anthropic_api_key
    elif settings.llm_api_key:
        options["api_key"] = settings.llm_api_key
    elif settings.llm_base_url:
        # The OpenAI client refuses to start without a key, but a local server
        # that doesn't check keys ignores it.
        options["api_key"] = "not-needed"
    return init_chat_model(settings.chat_model, **options)


def build_agent(model: BaseChatModel, tools: Sequence[BaseTool] = ()):
    return create_agent(model=model, tools=list(tools), system_prompt=SYSTEM_PROMPT)


def message_text(content: str | list) -> str:
    """Plain text of a message or chunk.

    vLLM sends content as a string; Claude sends a list of blocks, of which
    only the ``text`` blocks are answer text.
    """
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "")
        for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def answer_text(result: dict) -> str:
    """Pull the final answer out of an agent result as plain text."""
    return message_text(result["messages"][-1].content)
