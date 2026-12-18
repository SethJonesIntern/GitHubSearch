"""AST binding rules keyed by API identity after import or receiver resolution."""
import ast
from dataclasses import dataclass

from Applications.keep_frequency import category


@dataclass(frozen=True)
class BindingStrategy:
    kind: str
    configured_object: str
    source: str
    keywords: tuple[str, ...] = ("tools",)
    tools_position: int | None = None
    variadic_tools: bool = False


BINDING_STRATEGIES = {
    # Record tool_choice separately. Resolve provider implementations before extending this rule to other model types.
    "langchain_openai.ChatOpenAI.bind_tools": BindingStrategy(
        "method", "return_value",
        "https://reference.langchain.com/python/langchain-openai/chat_models/base/BaseChatOpenAI/bind_tools",
        tools_position=0,
    ),
    "langchain.agents.create_agent": BindingStrategy(
        "factory", "return_value",
        "https://reference.langchain.com/python/langchain/agents/factory/create_agent",
        tools_position=1,
    ),
    # A ToolNode or dynamic model requires further tracing. Configured tools can be restricted for a specific model call.
    "langgraph.prebuilt.create_react_agent": BindingStrategy(
        "factory", "return_value",
        "https://reference.langchain.com/python/langgraph.prebuilt/langgraph/prebuilt/chat_agent_executor/create_react_agent",
        tools_position=1,
    ),
    "agents.Agent": BindingStrategy(
        "constructor", "return_value",
        "https://openai.github.io/openai-agents-python/tools/",
    ),
    # These inputs are additive. Trace a toolset provider to identify its members.
    "pydantic_ai.Agent": BindingStrategy(
        "constructor", "return_value",
        "https://ai.pydantic.dev/tools/",
        keywords=('tools', 'toolsets'),
    ),
    "pydantic_ai.Agent.tool": BindingStrategy(
        "decorator", "receiver",
        "https://ai.pydantic.dev/tools/",
        keywords=(),
    ),
    "pydantic_ai.Agent.tool_plain": BindingStrategy(
        "decorator", "receiver",
        "https://ai.pydantic.dev/tools/",
        keywords=(),
    ),
    # Follow the configured chat client type for the snapshot. A single callable or wrapped agent may occupy this slot.
    "agent_framework.openai.OpenAIChatCompletionClient.as_agent": BindingStrategy(
        "method", "return_value",
        "https://learn.microsoft.com/en-us/agent-framework/agents/tools/?pivots=programming-language-python",
    ),
}


# A workbench, plugin, or toolset still needs its members resolved. For a
# chat model's inherited bind method, verify provider support for the keyword.
BINDING_STRATEGIES.update({
    "agno.agent.Agent": BindingStrategy(
        "constructor", "return_value",
        "https://docs.agno.com/agents/usage/agent-with-tools",
    ),
    "crewai.Agent": BindingStrategy(
        "constructor", "return_value",
        "https://docs.crewai.com/en/concepts/agents",
    ),
    "swarm.Agent": BindingStrategy(
        "constructor", "return_value",
        "https://github.com/openai/swarm/blob/main/README.md",
        keywords=("functions",),
    ),
    "swarms.Agent": BindingStrategy(
        "constructor", "return_value",
        "https://github.com/kyegomez/swarms/blob/master/swarms/structs/agent.py",
    ),
    "haystack.components.agents.Agent": BindingStrategy(
        "constructor", "return_value",
        "https://github.com/deepset-ai/haystack/blob/main/haystack/components/agents/agent.py",
    ),
    "camel.agents.ChatAgent": BindingStrategy(
        "constructor", "return_value",
        "https://github.com/camel-ai/camel/blob/master/camel/agents/chat_agent.py",
        keywords=("tools", "external_tools",),
    ),
    "dspy.ReAct": BindingStrategy(
        "constructor", "return_value",
        "https://dspy.ai/3.0.4/api/modules/ReAct/",
        tools_position=1,
    ),
    "smolagents.CodeAgent": BindingStrategy(
        "constructor", "return_value",
        "https://huggingface.co/docs/smolagents/en/reference/agents",
        tools_position=0,
    ),
    "smolagents.ToolCallingAgent": BindingStrategy(
        "constructor", "return_value",
        "https://huggingface.co/docs/smolagents/en/reference/agents",
        tools_position=0,
    ),
    "autogen_agentchat.agents.AssistantAgent": BindingStrategy(
        "constructor", "return_value",
        "https://microsoft.github.io/autogen/stable/reference/python/autogen_agentchat.agents.html",
        keywords=("tools", "workbench",),
    ),
    "autogen_ext.agents.openai.OpenAIAssistantAgent": BindingStrategy(
        "constructor", "return_value",
        "https://microsoft.github.io/autogen/stable/reference/python/autogen_ext.agents.openai.html",
        tools_position=5,
    ),
    "autogen.ConversableAgent.register_for_llm": BindingStrategy(
        "decorator", "receiver",
        "https://github.com/microsoft/autogen/blob/v0.2.35/autogen/agentchat/conversable_agent.py",
        keywords=(),
    ),
    "semantic_kernel.Kernel.add_plugin": BindingStrategy(
        "method", "receiver",
        "https://github.com/microsoft/semantic-kernel/blob/main/python/semantic_kernel/functions/kernel_function_extension.py",
        keywords=("plugin",),
        tools_position=0,
    ),
    "astrbot.core.star.context.Context.add_llm_tools": BindingStrategy(
        "method", "receiver",
        "https://docs.astrbot.app/en/dev/star/guides/ai/tools.html",
        keywords=(),
        variadic_tools=True,
    ),
    "langchain_experimental.agents.create_pandas_dataframe_agent": BindingStrategy(
        "factory", "return_value",
        "https://github.com/langchain-ai/langchain-experimental/blob/main/libs/experimental/langchain_experimental/agents/agent_toolkits/pandas/base.py",
        keywords=("extra_tools",),
    ),
    "langchain_core.language_models.chat_models.BaseChatModel.bind": BindingStrategy(
        "method", "return_value",
        "https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/bind",
        keywords=("tools", "functions",),
    ),
})

# Only concrete providers with a documented or inherited bind_tools implementation.
_PROVIDER_BINDINGS = {
    "langchain_anthropic.ChatAnthropic":
        "https://reference.langchain.com/python/langchain-anthropic/chat_models/ChatAnthropic/bind_tools",
    "langchain_ollama.ChatOllama":
        "https://reference.langchain.com/python/langchain-ollama/chat_models/ChatOllama/bind_tools",
    "langchain_groq.ChatGroq":
        "https://reference.langchain.com/python/langchain-groq/chat_models/ChatGroq/bind_tools",
    "langchain_mistralai.ChatMistralAI":
        "https://reference.langchain.com/python/langchain-mistralai/chat_models/ChatMistralAI/bind_tools",
    "langchain_google_genai.ChatGoogleGenerativeAI":
        "https://reference.langchain.com/python/langchain-google-genai/chat_models/ChatGoogleGenerativeAI/bind_tools",
    "langchain_google_vertexai.ChatVertexAI":
        "https://reference.langchain.com/python/langchain-google-vertexai/chat_models/ChatVertexAI/bind_tools",
    "langchain_aws.ChatBedrock":
        "https://reference.langchain.com/python/langchain-aws/chat_models/bedrock/ChatBedrock/bind_tools",
    "langchain_nvidia_ai_endpoints.ChatNVIDIA":
        "https://reference.langchain.com/python/langchain-nvidia-ai-endpoints/chat_models/ChatNVIDIA/bind_tools",
    "langchain_cohere.ChatCohere":
        "https://reference.langchain.com/python/langchain-cohere/chat_models/ChatCohere/bind_tools",
    "langchain_deepseek.ChatDeepSeek":
        "https://reference.langchain.com/python/langchain-deepseek/chat_models/ChatDeepSeek/bind_tools",
    "langchain_together.ChatTogether":
        "https://reference.langchain.com/python/langchain-together/chat_models/ChatTogether",
    "langchain_xai.ChatXAI":
        "https://reference.langchain.com/python/langchain-xai/chat_models/ChatXAI",
    "langchain_perplexity.ChatPerplexity":
        "https://github.com/langchain-ai/langchain/blob/master/libs/partners/perplexity/langchain_perplexity/chat_models.py",
    "langchain_fireworks.ChatFireworks":
        "https://reference.langchain.com/python/langchain-fireworks/chat_models/ChatFireworks/bind_tools",
    "langchain_huggingface.ChatHuggingFace":
        "https://reference.langchain.com/python/langchain-huggingface/chat_models/huggingface/ChatHuggingFace/bind_tools",
    "langchain_openrouter.ChatOpenRouter":
        "https://reference.langchain.com/python/langchain-openrouter/chat_models/ChatOpenRouter/bind_tools",
    "langchain_community.chat_models.ChatTongyi":
        "https://github.com/langchain-ai/langchain-community/blob/main/libs/community/langchain_community/chat_models/tongyi.py",
}
BINDING_STRATEGIES.update({
    f"{provider}.bind_tools": BindingStrategy("method", "return_value", source, tools_position=0)
    for provider, source in _PROVIDER_BINDINGS.items()
})

# Two observed framework families still need a source-verified binding route.
FRAMEWORKS_WITHOUT_BINDING_RULE = {
    "mem0": "No verified binding rule for the studied memory add/search surface.",
    "graphrag": "No verified binding rule for the studied query surface.",
}

# The family index follows the paper's F3 grouping. API keys retain their exact
# package identities so similarly named constructors cannot match across families.
BINDINGS_BY_FRAMEWORK: dict[str, dict[str, BindingStrategy]] = {
    framework: {} for framework in FRAMEWORKS_WITHOUT_BINDING_RULE
}
for api, strategy in BINDING_STRATEGIES.items():
    family = category(api.split(".", 1)[0])
    BINDINGS_BY_FRAMEWORK.setdefault(family, {})[api] = strategy


def tool_arguments(resolved_api: str, call: ast.Call) -> dict[str, ast.expr]:
    """Return explicit tool slots as AST expressions for tracing in the caller's scope.

    An empty result means no supported explicit slot. Unpacking requires separate
    resolution. Tool-choice restrictions remain available on the original call.
    """
    rule = BINDING_STRATEGIES.get(resolved_api)
    if rule is None or rule.kind == "decorator":
        return {}
    slots = {kw.arg: kw.value for kw in call.keywords if kw.arg in rule.keywords}
    if rule.variadic_tools:
        # Preserve Starred nodes for downstream collection resolution.
        slots.update({f"args[{i}]": arg for i, arg in enumerate(call.args)})
    pos = rule.tools_position
    if pos is not None and pos < len(call.args):
        if not any(isinstance(arg, ast.Starred) for arg in call.args[:pos + 1]):
            slots[rule.keywords[0]] = call.args[pos]
    return slots


def decorator_binding(
    resolved_api: str,
    decorator: ast.expr,
    definition: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[ast.expr, ast.FunctionDef | ast.AsyncFunctionDef] | None:
    """Return the receiving agent and function registered by its decorator."""
    rule = BINDING_STRATEGIES.get(resolved_api)
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if rule and rule.kind == "decorator" and isinstance(target, ast.Attribute):
        return target.value, definition
    return None
