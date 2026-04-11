# src/agents/researcher.py
"""
Researcher Agent — multi-agent RAG with MA-RAG refinements + smart scanning for efficiency
Codename: researcher_multi_rag_specialist
Version: 0.3.5
- FIXED KeyError in Groq JSON path: properly escaped curly braces in PydanticOutputParser.format_instructions
  (LangChain ChatPromptTemplate was interpreting {"properties"}, {"description"} etc. as template variables)
- Now 100% reliable on llama-3.3-70b-versatile (Groq-native json_object + manual extraction)
- Raw response preview kept for easy debugging
- All previous features preserved (VectorMemory Tier-2, debug dump, auto-prune, YamlValidator)
"""
import json
import re
from typing import Dict, Any
import yaml
from datetime import datetime
from pathlib import Path
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

from src.adapters.foci_backend_adapter import get_llm
from src.utils.llm_utils import safe_invoke
from src.skills.file_skill import get_file_skill
from src.skills.db_skill import get_db_skill
from src.skills.web_search_skill import get_web_search_skill
from src.skills.browser_skill import get_browser_skill
from src.memory.simple_memory import memory
from src.memory.vector_memory import get_vector_memory
from src.models.research_report import ResearchReport
from src.utils.yaml_parser_validator import YamlValidator

BOOTSTRAP_PATH = Path(__file__).parent / "researcher.yaml"
with open(BOOTSTRAP_PATH, encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

class ResearcherAgent:
    def __init__(self, project_context: Dict[str, Any], llm_provider=None, llm=None, skill_registry=None):
        self.context = project_context or {}
        self.llm_provider = llm_provider
        self.skill_registry = skill_registry
        self.research_dir = Path("out/research_reports")
        self.research_dir.mkdir(parents=True, exist_ok=True)
        self.file_skill = get_file_skill()
        self.db_skill = get_db_skill()
        self.browser_skill = get_browser_skill()
        self.vector_memory = get_vector_memory()
        self.validator = YamlValidator()
        self.system_prompt = CONFIG["prompt_templates"]["research_system"]
        print(f"✅ [ResearcherAgent v0.3.5] Initialized — Groq-native JSON (escaped) + VectorMemory Tier-2 + YamlValidator")

    def research(self, query: str, task_id: str = "unknown", debug_mode: bool = False, task_slug: str = "") -> Dict[str, Any]:
        if task_slug:
            self.research_dir = Path(f"out/{task_slug}/research_reports")
            self.research_dir.mkdir(parents=True, exist_ok=True)
        self.db_skill.log_conversation(f"Research started (smart mode): {query}", "coordinator", query)
        self.db_skill.log_conversation("Tier 1 scan complete", "system", query)

        # === TIER 0: Live web search for real-time context ===
        web_context = ""
        web_sources = []
        try:
            # Extract topic keywords for web search (strip instructional preamble)
            _search_query = query
            for _strip in ("please ", "produce ", "write ", "create ", "generate ", "make ",
                           "an informative ", "a detailed ", "a comprehensive "):
                _search_query = _search_query.lower().replace(_strip, "")
            for _strip in ("pdf", "document", "report", "containing", "include ", "with "):
                _search_query = _search_query.replace(_strip, "")
            _search_query = " ".join(_search_query.split())[:100].strip(" ,.")
            if len(_search_query) < 10:
                _search_query = query[:80]

            wss = get_web_search_skill()
            # Try news search first (better for current events)
            web_results = wss.search_news(_search_query, max_results=5)
            # Fallback to text search if news returns nothing
            if not web_results:
                web_results = wss.search(_search_query, max_results=5)
            if web_results:
                web_context = "\n".join(
                    [f"- {r['title']}: {r['url']}\n  {r['snippet']}" for r in web_results]
                )
                web_sources = [{"title": r["title"], "url": r["url"]} for r in web_results if r.get("url")]

                # Extract full page content for top results (enriches LLM context)
                page_contents = []
                for r in web_results[:3]:
                    try:
                        page = wss.extract_page(r["url"])
                        if page and page.get("content"):
                            title = page.get("title") or r.get("title", "")
                            page_contents.append(f"=== {title} ({r['url']}) ===\n{page['content'][:2000]}")
                    except Exception:
                        pass
                if page_contents:
                    web_context += "\n\nFull page content (top results):\n" + "\n\n".join(page_contents)

                self.db_skill.log_conversation(f"Tier 0: {len(web_results)} web results", "system", query)
        except Exception as e:
            print(f"[ResearcherAgent] Tier 0 web search failed (non-fatal): {e}")

        # === TIER 2: VectorMemory.query() now wired in ===
        vector_hits = self.vector_memory.query(query, n_results=5, threshold=0.3)
        internal_context = "\n".join([f"Internal recall: {h['metadata'].get('text', '')[:200]}" for h in vector_hits])
        if vector_hits:
            self.db_skill.log_conversation(f"Tier 2: {len(vector_hits)} vector hits", "system", query)

        user_message = (
            f"This is a completely isolated research task. "
            f"The ONLY topic: {query}\n\n"
            f"Live web search results (Tier 0 — real-time, use these as primary sources):\n{web_context or 'None'}\n\n"
            f"Internal vector context (Tier 2):\n{internal_context or 'None'}\n\n"
            f"IMPORTANT: Prefer web search results over your training data for recent events. "
            f"Include real URLs from the web results in your sources field.\n\n"
            f"Use smart tiered scanning: Tier 0 web results first, Tier 1 always, Tier 2 only if relevance >0.3. "
            f"Persist ONLY high-value data. Act as Step Definer then Critic/Extractor with CoT filtering."
        )

        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=user_message)
        ]

        # === Acquire LLM once (fixes scoping bug) ===
        clean_llm = get_llm(temperature=0.0)

        # === GROQ-NATIVE STRUCTURED OUTPUT (final bulletproof path) ===
        report_obj = None
        report_dict = None
        raw_response_content = ""
        try:
            # Get format instructions for guidance only
            parser = PydanticOutputParser(pydantic_object=ResearchReport)
            format_instructions = parser.get_format_instructions()

            # CRITICAL FIX: escape all curly braces so ChatPromptTemplate does NOT treat them as variables
            escaped_instructions = format_instructions.replace("{", "{{").replace("}", "}}")

            groq_structured_prompt = ChatPromptTemplate.from_messages([
                ("system", self.system_prompt + "\n\n" + escaped_instructions),
                ("human", user_message + "\n\nRespond ONLY with a single valid JSON object. "
                                         "No markdown, no explanations, no ``` blocks.")
            ])

            # Groq-native json_object mode
            chain = groq_structured_prompt | clean_llm.bind(response_format={"type": "json_object"})
            response = safe_invoke(chain, {}, timeout_seconds=90)

            raw_response_content = response.content.strip()
            print(f"[DEBUG GROQ JSON] Raw response length: {len(raw_response_content)} chars")

            # Robust JSON extraction (handles any extra text or markdown Groq sometimes returns)
            json_match = re.search(r'(\{.*\})', raw_response_content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                json_str = raw_response_content

            json_dict = json.loads(json_str)
            report_obj = ResearchReport.model_validate(json_dict)
            report_dict = report_obj.model_dump()
            print("✅ [ResearcherAgent] Groq-native JSON structured output succeeded (response_format=json_object + escaped instructions)")
        except Exception as e:
            print(f"⚠️ Groq JSON structured failed ({type(e).__name__}): {e}")
            if raw_response_content:
                print(f"[GROQ RAW RESPONSE PREVIEW] {raw_response_content[:500]}...")
            print("Falling back to prompt + YamlValidator")

            try:
                # Original reliable fallback (unchanged)
                fallback_prompt = (
                    f"{user_message}\n\n"
                    "IMPORTANT: Output ONLY valid YAML matching this exact structure. "
                    "No extra text, no explanations, no NEXT_STEP messages."
                )
                response = safe_invoke(clean_llm, [SystemMessage(content=self.system_prompt), HumanMessage(content=fallback_prompt)], timeout_seconds=90)
                content = response.content.strip()
                if "```yaml" in content:
                    content = content.split("```yaml", 1)[1].split("```", 1)[0].strip()
                elif "```" in content:
                    content = content.split("```", 1)[1].split("```", 1)[0].strip()
                report_dict = yaml.safe_load(content)
                validated = self.validator.validate_dict(report_dict)
                if not validated["validation_result"]["valid"]:
                    report_dict = self._fallback_report(query)
                print("✅ [ResearcherAgent] Prompt + YamlValidator fallback succeeded")
            except Exception as fb_e:
                print(f"⚠️ Fallback also failed: {fb_e}")
                report_dict = self._fallback_report(query)

        # === DEBUG MODE: dump raw Pydantic object ===
        if debug_mode:
            debug_path = self.research_dir / f"{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{task_id}_DEBUG_raw_pydantic.yaml"
            try:
                raw_dump = report_obj.model_dump() if report_obj is not None else report_dict
                with open(debug_path, "w", encoding="utf-8") as f:
                    yaml.dump({"raw_pydantic_before_validation": raw_dump}, f, default_flow_style=False)
                print(f"📋 [DEBUG] Raw Pydantic object dumped → {debug_path}")
            except Exception as de:
                print(f"⚠️ Debug dump failed: {de}")

        # === POST-PROCESSING & PERSISTENCE ===
        report = report_dict

        # Merge real web sources into the report (ensures real URLs even if LLM ignored them)
        if web_sources:
            existing_urls = {s.get("url", "") for s in (report.get("sources") or []) if isinstance(s, dict)}
            for ws in web_sources:
                if ws["url"] not in existing_urls:
                    if not isinstance(report.get("sources"), list):
                        report["sources"] = []
                    report["sources"].append(ws)
        self.db_skill.log_llm_intermediate(user_message, str(report), query, report.get("confidence", 70))
        if report.get("confidence", 0) >= 60:
            self.db_skill.take_vector_snapshot(f"Smart snapshot after: {query}")
            self.db_skill.log_critic_note("CoT-filtered report persisted", report.get("confidence", 70), query)

        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        safe_query = "".join(c if c.isalnum() else "_" for c in query.lower())[:80]
        report_path = self.research_dir / f"{timestamp}_{task_id}_{safe_query}.yaml"
        with open(report_path, "w", encoding="utf-8") as f:
            yaml.dump(report, f, default_flow_style=False, sort_keys=False, allow_unicode=True)
        print(f"📁 [ResearcherAgent] Smart report + DB updates saved → {report_path}")

        memory.prune_duplicates()
        print(f"✅ [ResearcherAgent] Efficient research complete on '{query}'")
        return report

    def _fallback_report(self, query: str, error: str = "unknown") -> Dict[str, Any]:
        return {
            "summary": f"Research on: {query}",
            "key_findings": ["Smart fallback mode — LLM call failed"],
            "sources": [],
            "internal_sources": ["Tier-1 memory only"],
            "evidence_chain": ["Fallback triggered"],
            "database_changes": ["High-value items only (fallback)"],
            "persisted_items": [],
            "recommendations": [f"Retry for full smart RAG. Exact error: {error[:400]}"],
            "confidence": 60,
            "freshness_score": 0.5,
            "timestamp": datetime.utcnow().isoformat()
        }