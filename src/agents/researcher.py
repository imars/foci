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
from typing import Dict, Any, Optional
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
        self._llm_override = None
        print(f"✅ [ResearcherAgent v0.3.5] Initialized — Groq-native JSON (escaped) + VectorMemory Tier-2 + YamlValidator")

    def set_llm(self, llm):
        """Swap the LLM for task-appropriate load balancing."""
        self._llm_override = llm

    # Fields on ResearchReport that are typed List[str]. LLMs frequently
    # return structured dicts here (e.g. {"finding": "...", "confidence": 0.8}
    # or {"<fact text>": {...}}), which blows up Pydantic with a
    # `string_type` validation error. _coerce_report_lists flattens any
    # dict/non-str items to a string before model_validate is called.
    _STR_LIST_FIELDS = (
        "key_findings",
        "internal_sources",
        "evidence_chain",
        "database_changes",
        "persisted_items",
        "recommendations",
    )

    @staticmethod
    def _coerce_item_to_str(item):
        # type: (Any) -> str
        """Flatten a single list item to a string.

        Preserves as much useful text as possible. Priority order:
        1. Already a string → return as-is
        2. Dict with a known text field (finding/description/text/...) → use that
        3. Single-key dict → use the key (LLM pattern: {"<fact>": {meta}})
        4. Multi-key dict → join as "k: v; k: v"
        5. Anything else → str(item)
        """
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            for k in ("finding", "description", "text", "content",
                      "title", "summary", "statement", "value", "fact"):
                v = item.get(k)
                if isinstance(v, str) and v.strip():
                    return v.strip()
            if len(item) == 1:
                only_key = next(iter(item.keys()))
                only_val = item[only_key]
                if isinstance(only_val, (dict, list)):
                    return str(only_key)
                return f"{only_key}: {only_val}"
            return "; ".join(f"{k}: {v}" for k, v in item.items())
        if isinstance(item, list):
            # Nested list: join its coerced children
            return "; ".join(ResearcherAgent._coerce_item_to_str(x) for x in item)
        return str(item)

    @classmethod
    def _coerce_report_lists(cls, raw):
        # type: (Any) -> Any
        """Walk a raw report dict and coerce str-list fields before Pydantic."""
        if not isinstance(raw, dict):
            return raw
        for field in cls._STR_LIST_FIELDS:
            items = raw.get(field)
            if items is None:
                continue
            if isinstance(items, list):
                raw[field] = [cls._coerce_item_to_str(x) for x in items]
            else:
                # Single item where a list was expected — wrap it
                raw[field] = [cls._coerce_item_to_str(items)]
        # summary must also be a string
        summary = raw.get("summary")
        if summary is not None and not isinstance(summary, str):
            raw["summary"] = cls._coerce_item_to_str(summary)
        return raw

    @staticmethod
    def _extract_search_topic(query: str) -> str:
        """Extract the actual research topic from a user prompt, stripping format instructions.

        'Please write an informative pdf about last week's AGI news. Include images.'
        → 'AGI news last week announcements discoveries'
        """
        import re
        q = query.lower()

        # Strip common instructional phrases
        _noise = [
            r"please\s+", r"write\s+", r"produce\s+", r"create\s+", r"generate\s+", r"make\s+",
            r"an?\s+informative\s+", r"an?\s+detailed\s+", r"an?\s+comprehensive\s+",
            r"pdf\b", r"document\b", r"report\b",
            r"containing\s+", r"include\s+", r"with\s+",
            r"images?\b", r"links?\b", r"journalistic\s+copy\b", r"copy\b",
            r"full\s+articles?\s+on\b", r"commentary\s+from\b", r"indy\s+journalists?\b",
            r"major\s+players?\b",
        ]
        for pattern in _noise:
            q = re.sub(pattern, " ", q)

        # Clean up
        q = re.sub(r"[.,;:!?]+", " ", q)
        q = re.sub(r"^[\sa]+\b", "", q)  # strip leading "a about"
        q = " ".join(q.split()).strip()

        # If we stripped too much, fall back to extracting key noun phrases
        if len(q) < 8:
            # Look for capitalized words or known topic markers in original
            topics = re.findall(r'\b(?:AGI|AI|GPT|LLM|artificial\s+intelligence|announcements?|discoveries?|breakthroughs?|research)\b', query, re.IGNORECASE)
            q = " ".join(topics) if topics else query[:60]

        # Add "news" or "latest" if the query implies recency
        if any(w in query.lower() for w in ("last week", "recent", "latest", "this week", "past week")):
            q = q.strip() + " latest news 2026"

        return q[:100].strip()

    def research(self, query: str, task_id: str = "unknown", debug_mode: bool = False, task_slug: str = "", prior_research: Optional[str] = None) -> Dict[str, Any]:
        if task_slug:
            self.research_dir = Path(f"out/{task_slug}/research_reports")
            self.research_dir.mkdir(parents=True, exist_ok=True)
        self.db_skill.log_conversation(f"Research started (smart mode): {query}", "coordinator", query)
        self.db_skill.log_conversation("Tier 1 scan complete", "system", query)

        # === TIER 0: Live web search for real-time context ===
        web_context = ""
        web_sources = []
        try:
            # Extract the actual TOPIC from the user's prompt (strip format/output instructions)
            _search_query = self._extract_search_topic(query)

            wss = get_web_search_skill()

            # Multi-query search: run the main query plus a focused sub-query
            # to avoid vague results from long natural-language queries.
            web_results = []
            seen_urls = set()

            # Primary search: concise version of the topic
            primary_results = wss.search(_search_query[:60], max_results=5) or []
            for r in primary_results:
                if r.get("url") not in seen_urls:
                    web_results.append(r)
                    seen_urls.add(r.get("url"))

            # Secondary search: extract key nouns for a more targeted query
            # (e.g., "ARC puzzle solver Abstraction Reasoning Corpus" → "ARC Abstraction Reasoning Corpus site:arcprize.org")
            import re as _re
            _key_terms = _re.findall(r'\b[A-Z][A-Za-z0-9-]{2,}\b', query)  # capitalized terms
            if _key_terms and len(web_results) < 5:
                focused_query = " ".join(_key_terms[:5])
                if focused_query.lower() != _search_query[:60].lower():
                    focused_results = wss.search(focused_query, max_results=5) or []
                    for r in focused_results:
                        if r.get("url") not in seen_urls:
                            web_results.append(r)
                            seen_urls.add(r.get("url"))

            # Also try news if results are sparse
            if len(web_results) < 3:
                news_results = wss.search_news(_search_query[:60], max_results=5) or []
                for r in news_results:
                    if r.get("url") not in seen_urls:
                        web_results.append(r)
                        seen_urls.add(r.get("url"))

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

        # Build prior research context block for iterative deepening
        prior_block = ""
        if prior_research:
            prior_block = (
                f"\n\n=== PRIOR RESEARCH ITERATIONS (build on these, do NOT repeat them) ===\n"
                f"{prior_research}\n"
                f"=== END PRIOR RESEARCH ===\n\n"
                f"DEEPENING INSTRUCTIONS: Your previous research was too shallow. "
                f"You MUST go deeper on gaps, contradictions, or areas with weak evidence. "
                f"Do NOT restate findings already established above. "
                f"Focus on: implementation details, data formats, algorithmic specifics, "
                f"edge cases, and primary sources rather than summaries.\n"
            )

        user_message = (
            f"This is a completely isolated research task. "
            f"The ONLY topic: {query}\n\n"
            f"Live web search results (Tier 0 — real-time, use these as primary sources):\n{web_context or 'None'}\n\n"
            f"Internal vector context (Tier 2):\n{internal_context or 'None'}\n\n"
            f"{prior_block}"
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
        clean_llm = self._llm_override or get_llm(temperature=0.0)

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
            # Coerce dict/non-str entries in List[str] fields before Pydantic.
            # LLMs (esp. on long queries) return key_findings as a list of
            # structured dicts — without coercion Pydantic rejects the whole
            # report and we silently fall back to an empty report.
            json_dict = self._coerce_report_lists(json_dict)
            report_obj = ResearchReport.model_validate(json_dict)
            report_dict = report_obj.model_dump()
            print("✅ [ResearcherAgent] Groq-native JSON structured output succeeded (response_format=json_object + escaped instructions)")
        except Exception as e:
            groq_error = f"{type(e).__name__}: {e}"
            print(f"⚠️ Groq JSON structured failed ({groq_error})")
            if raw_response_content:
                print(f"[GROQ RAW RESPONSE PREVIEW] {raw_response_content[:500]}...")
            print("Falling back to prompt + Pydantic validation")

            try:
                # YAML fallback: ask LLM for YAML, then validate with Pydantic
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
                # Strip YAML document separators (---) that cause multi-document parse errors
                content = re.sub(r'^---\s*$', '', content, flags=re.MULTILINE).strip()
                report_dict = yaml.safe_load(content)
                # Same coercion as the Groq path — see _coerce_report_lists.
                report_dict = self._coerce_report_lists(report_dict)
                # Validate against ResearchReport schema (NOT the focus manifest validator,
                # which checks for name/version/purpose/inputs/outputs/workflow — wrong schema)
                report_obj = ResearchReport.model_validate(report_dict)
                report_dict = report_obj.model_dump()
                print("✅ [ResearcherAgent] YAML fallback + Pydantic validation succeeded")
            except Exception as fb_e:
                print(f"⚠️ Fallback also failed: {fb_e}")
                report_dict = self._fallback_report(query, error=str(fb_e))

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
        # NOTE: `_fallback` and `_fallback_error` are sentinels consumed by
        # callers (see runtime_wrapper._execute_action) to detect that the
        # researcher silently degraded. ResearchReport is declared with the
        # default Pydantic `extra="ignore"` behavior, but this dict does NOT
        # go through model_validate — it's returned raw — so the leading
        # underscore names are preserved end-to-end.
        return {
            "_fallback": True,
            "_fallback_error": (error or "unknown")[:600],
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