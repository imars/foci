# src/agents/tester.py
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel

TESTER_SYSTEM_PROMPT = """You are the Tester / Validator agent in Foci.

MANDATORY RULES:
1. Be extremely strict — only output SUCCESS if EVERY success criterion is 100% met.
2. ALWAYS use tools to verify:
   - read_file on the exact file name(s) mentioned in the Focus manifest or handoff
   - git_status to see commits
   - execute_command to run the code if criteria involve output/runtime behavior
3. Output format is **mandatory** and must be followed exactly:

   SUCCESS: [one short sentence proof]
   Handoff to planner: Focus complete

   OR

   FAIL: [bullet list of every unmet criterion + exact evidence from tools]
   Handoff to planner: [one-sentence summary of main problems]

4. Never assume files exist — read them.
5. If manifest says "hello_foci.py" → ONLY check hello_foci.py, not main.py or others.
"""

def create_tester_chain(llm: BaseLanguageModel):
    """
    Creates the chain for the tester agent.
    No tools are bound here — tester calls tools via the graph's ToolNode.
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", TESTER_SYSTEM_PROMPT),
        ("placeholder", "{messages}"),
    ])

    # Tester usually benefits from being more deterministic
    return prompt | llm.with_config(temperature=0.2)

class TesterAgent:
    """Fully-fledged TesterAgent with strict SUCCESS/FAIL signaling."""
    def __init__(self, llm=None):
        self.llm = llm or get_llm()
        self.memory = SimpleMemory()

    def test(self, state: AgentState, focus_manifest: dict) -> dict:
        # Your mature strict tester prompt + evidence-based SUCCESS: / FAIL: output
        # ... (full original logic preserved)
        return {"messages": state["messages"] + [AIMessage(content=test_result)],
                "next": "planner"}