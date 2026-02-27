"""
pip install -U langchain langchain-openai pydantic

export OPENAI_API_KEY="c7295fe6-1d32-4635-a7d6-717e3111c530"
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict, Callable

from pydantic import BaseModel, Field

from langchain.agents import create_agent, AgentState
from langchain.agents.middleware import (
    wrap_model_call,
    wrap_tool_call,
    dynamic_prompt,
    ModelRequest,
)
from langchain.agents.structured_output import ToolStrategy

from langchain.tools import tool
from langchain.messages import ToolMessage, AIMessage, HumanMessage
from langchain_openai import ChatOpenAI


# =========================
# 1) Tools（静态工具）
# =========================
@tool
def public_search(query: str) -> str:
    """Public: pretend web search (demo)."""
    # 真实项目里你会接 SerpAPI / Tavily / 自建检索服务
    return f"[public_search] Top results for: {query} -> (demo result A, demo result B)"


@tool
def add(a: float, b: float) -> float:
    """Add two numbers reliably."""
    return a + b


# 一个“敏感工具”（只允许认证后使用）
@tool
def private_customer_lookup(customer_id: str) -> str:
    """Private: lookup customer info (requires authentication)."""
    # 真实项目里你会查数据库/CRM
    return f"[private_customer_lookup] customer_id={customer_id} -> (demo: tier=gold, churn_risk=0.12)"


# =========================
# 2) 动态工具（运行时注入）
# =========================
@tool
def calculate_tip(bill_amount: float, tip_percentage: float = 20.0) -> str:
    """Calculate tip and total."""
    tip = bill_amount * (tip_percentage / 100.0)
    total = bill_amount + tip
    return f"Tip=${tip:.2f}, Total=${total:.2f}"


# =========================
# 3) 自定义 State / Memory（短期记忆）
#    —— 通过 state_schema 把更多字段放进 Agent state
#    （只继承 AgentState，避免与 TypedDict 的元类冲突）
# =========================
class MyState(AgentState):
    authenticated: bool
    user_preferences: dict


# =========================
# 4) Runtime Context（可选，但常用）
#    —— 给 middleware / 动态 prompt / 权限等用
# =========================
@dataclass
class Context:
    user_role: str  # "viewer" / "admin" / ...


# =========================
# 5) Structured Output Schema（结构化输出）
# =========================
class FinalAnswer(BaseModel):
    answer: str = Field(..., description="Final response to the user.")
    tools_used: list[str] = Field(default_factory=list, description="Which tools were used.")
    confidence: float = Field(..., ge=0.0, le=1.0, description="0~1 confidence score.")


# =========================
# 6) Middleware（核心！）
#    - 动态 system prompt
#    - 动态模型选择（wrap_model_call）
#    - 动态工具注入 + 工具权限过滤（wrap_model_call）
#    - 工具错误处理（wrap_tool_call）
#    - 运行时注册的动态工具执行路由（wrap_tool_call）
# =========================

# 6.1 Dynamic system prompt
@dynamic_prompt
def role_based_prompt(request: ModelRequest) -> str:
    role = "viewer"
    if request.runtime and request.runtime.context:
        role = getattr(request.runtime.context, "user_role", "viewer")

    base = "You are a helpful assistant. Be concise and accurate."
    if role == "admin":
        return base + " You may use private tools if authenticated."
    return base + " Use only public tools unless explicitly allowed."


# 6.2 Dynamic model selection + dynamic tool set (permissions / stage)
basic_model = ChatOpenAI(model="gpt-4.1-mini", temperature=0.2)
advanced_model = ChatOpenAI(model="gpt-4.1", temperature=0.1)

@wrap_model_call
def dynamic_model_and_tools(request: ModelRequest, handler):
    # --- dynamic model selection (based on conversation length) ---
    msg_count = len(request.state["messages"])
    model = advanced_model if msg_count > 6 else basic_model

    # --- tool filtering by authentication ---
    authenticated = bool(request.state.get("authenticated", False))
    tools = list(request.tools)

    # 未认证：移除私有工具
    if not authenticated:
        tools = [t for t in tools if t.name != "private_customer_lookup"]

    # --- runtime tool registration: add calculate_tip dynamically ---
    # 这里演示：总是额外加一个工具（真实项目可按 feature flag / 用户偏好 / 场景加）
    tools = [*tools, calculate_tip]

    # Apply override then call handler
    return handler(request.override(model=model, tools=tools))


# 6.3 Tool error handling + dynamic tool execution routing
@wrap_tool_call
def tool_error_and_dynamic_routing(request, handler):
    try:
        # 如果是运行时注入的动态工具，需要告诉 agent 用哪个可执行对象
        if request.tool_call["name"] == "calculate_tip":
            return handler(request.override(tool=calculate_tip))
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Tool error: {type(e).__name__}: {e}",
            tool_call_id=request.tool_call["id"],
        )


# =========================
# 7) Build Agent（把所有组件拼起来）
# =========================
agent = create_agent(
    model=basic_model,  # 默认模型（会被 middleware 动态替换）
    tools=[public_search, add, private_customer_lookup],  # 静态工具（会被 middleware 过滤/扩展）
    system_prompt="You are a helpful assistant.",  # 静态 system prompt（也可不给，演示用）
    middleware=[
        role_based_prompt,              # 动态 prompt（系统提示）
        dynamic_model_and_tools,        # 动态模型 + 动态工具集
        tool_error_and_dynamic_routing, # 工具错误处理 + 动态工具路由
    ],
    state_schema=MyState,              # 自定义 state（memory）
    context_schema=Context,            # runtime context schema
    response_format=ToolStrategy(FinalAnswer),  # Structured output（工具策略）
)


# =========================
# 8) Invocation（invoke + stream）
# =========================
if __name__ == "__main__":
    # 初始 state（包含 messages + 你自定义字段）
    initial_state = {
        "messages": [
            {"role": "user", "content": "Find something about LangChain agents, then calculate 15% tip on $85."}
        ],
        "authenticated": False,
        "user_preferences": {"style": "concise"},
    }

    # ---- invoke: 直接拿最终 state（包含 structured_response）----
    result = agent.invoke(initial_state, context=Context(user_role="viewer"))
    print("\n=== Final structured_response ===")
    print(result["structured_response"])
    # 你也可以看最后一条消息
    print("\n=== Last message ===")
    print(result["messages"][-1].content)

    # ---- stream: 看 agent 中间步骤（模型输出 / 工具调用）----
    print("\n=== Streaming ===")
    for chunk in agent.stream(
        {
            "messages": [{"role": "user", "content": "Use search to get 2 key points about agents. Then add 3.5 + 4.2."}],
            "authenticated": True,  # 这次给认证，私有工具也可用（如果模型需要）
            "user_preferences": {"style": "concise"},
        },
        context=Context(user_role="admin"),
        stream_mode="values",
    ):
        latest = chunk["messages"][-1]
        if isinstance(latest, HumanMessage) and latest.content:
            print("User:", latest.content)
        elif isinstance(latest, AIMessage):
            if latest.tool_calls:
                print("Tool calls:", [tc["name"] for tc in latest.tool_calls])
            elif latest.content:
                print("Agent:", latest.content)
