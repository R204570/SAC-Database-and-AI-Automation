from __future__ import annotations

import json
import os
from typing import Any, TypedDict

import httpx

from .search_engine import LocalSacSearchEngine

try:
    from groq import Groq

    GROQ_AVAILABLE = True
except ImportError:
    Groq = None
    GROQ_AVAILABLE = False

try:
    from langgraph.errors import GraphRecursionError
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH_AVAILABLE = True
except ImportError:
    GraphRecursionError = RuntimeError
    LANGGRAPH_AVAILABLE = False
    END = "__end__"
    START = "__start__"
    StateGraph = None


class AgentState(TypedDict, total=False):
    payload: dict[str, Any]
    deterministic: dict[str, Any]
    query_text: str
    form_context: dict[str, Any]
    facts: dict[str, Any]
    messages: list[dict[str, Any]]
    tool_trace: list[dict[str, Any]]
    llm_runtime: dict[str, Any]
    final_resolution: dict[str, Any] | None
    error: str | None


class OllamaSacAgent:
    def __init__(
        self,
        search_engine: LocalSacSearchEngine,
        *,
        ollama_host: str | None = None,
        model: str | None = None,
        timeout_seconds: float = 180.0,
        max_steps: int = 6,
    ) -> None:
        self.search_engine = search_engine
        self.ollama_host = (ollama_host or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL") or "qwen3.5:9b"
        self.groq_api_key = (os.getenv("GROQ_API_KEY") or "").strip()
        self.groq_model = os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile"
        self.groq_temperature = float(os.getenv("GROQ_TEMPERATURE") or "1")
        self.groq_top_p = float(os.getenv("GROQ_TOP_P") or "1")
        self.groq_max_completion_tokens = int(os.getenv("GROQ_MAX_COMPLETION_TOKENS") or "1024")
        self.timeout_seconds = timeout_seconds
        self.max_steps = max_steps
        self.graph = self._build_graph() if LANGGRAPH_AVAILABLE else None

    def search(self, payload: dict[str, Any]) -> dict[str, Any]:
        deterministic = self.search_engine.search(payload)
        health = self.healthcheck()
        llm_runtime = self._build_llm_runtime(health)

        # The SAC service code is resolved deterministically (TF-IDF over the
        # explanatory notes). The *rate clause* under that heading is the hard,
        # nuanced decision, so we hand it to the LLM: it reads the competing
        # legal descriptions + conditions and picks the correct row. TF-IDF is
        # only the fallback when no LLM provider is reachable.
        if not llm_runtime["provider_order"]:
            return self._deterministic_fallback_response(
                deterministic,
                reason="Neither Groq nor Ollama is currently configured and available enough to run the agent.",
                health=health,
                llm_runtime=llm_runtime,
            )

        candidates = deterministic.get("candidates") or []
        rates = deterministic.get("rates") or []
        if not candidates or not rates:
            return self._deterministic_fallback_response(
                deterministic,
                reason="No SAC candidates or rate rows were available for the LLM to choose from.",
                health=health,
                llm_runtime=llm_runtime,
            )

        try:
            decision = self._select_rate_entry(payload, deterministic, llm_runtime)
        except Exception as exc:
            return self._deterministic_fallback_response(
                deterministic,
                reason=f"LLM rate selection failed: {exc}",
                health=health,
                llm_runtime=llm_runtime,
            )

        rate_entry_id = (decision or {}).get("rate_entry_id")
        valid_ids = {rate["rate_entry_id"] for rate in rates}
        if not rate_entry_id or rate_entry_id not in valid_ids:
            return self._deterministic_fallback_response(
                deterministic,
                reason="The LLM did not return a valid rate_entry_id from the candidate set.",
                health=health,
                llm_runtime=llm_runtime,
            )

        missing_facts = [str(item) for item in (decision.get("missing_facts") or [])]
        result = self.search_engine.apply_rate_choice(
            deterministic,
            rate_entry_id,
            missing_facts=missing_facts,
        )
        result["engine_mode"] = "llm_rate_selection"
        result["orchestration"] = "groq_clause_decider"
        result["agent"] = {
            "enabled": True,
            "provider": decision.get("provider"),
            "model": decision.get("model"),
            "langgraph_available": LANGGRAPH_AVAILABLE,
            "chosen_rate_entry_id": rate_entry_id,
            "confidence": decision.get("confidence", "medium"),
            "reason": decision.get("reason", ""),
            "summary": decision.get("reason", ""),
            "follow_up_question": decision.get("follow_up_question", ""),
            "missing_facts": missing_facts,
            "health": health,
        }
        return result

    def healthcheck(self) -> dict[str, Any]:
        groq_status = self._groq_health()
        ollama_status = self._ollama_health()

        provider_order = []
        if groq_status["configured"] and groq_status["client_available"]:
            provider_order.append("groq")
        if ollama_status["ollama_server_reachable"] and ollama_status.get("active_model"):
            provider_order.append("ollama")

        active_provider = provider_order[0] if provider_order else None
        active_model = self._model_for_provider(active_provider, ollama_status)

        return {
            "preferred_provider_order": provider_order,
            "active_provider": active_provider,
            "active_model": active_model,
            "langgraph_available": LANGGRAPH_AVAILABLE,
            "groq": groq_status,
            "ollama": ollama_status,
            "ollama_server_reachable": ollama_status["ollama_server_reachable"],
            "model": active_model or self.groq_model or self.model,
            "ollama_host": self.ollama_host,
        }

    def _build_graph(self):
        builder = StateGraph(AgentState)
        builder.add_node("prepare", self._prepare_node)
        builder.add_node("assistant", self._assistant_node)
        builder.add_node("tools", self._tools_node)
        builder.add_node("finalize", self._finalize_node)
        builder.add_edge(START, "prepare")
        builder.add_edge("prepare", "assistant")
        builder.add_conditional_edges(
            "assistant",
            self._route_after_assistant,
            {"tools": "tools", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "tools",
            self._route_after_tools,
            {"assistant": "assistant", "finalize": "finalize"},
        )
        builder.add_edge("finalize", END)
        return builder.compile()

    def _run_loop(
        self,
        payload: dict[str, Any],
        deterministic: dict[str, Any],
        llm_runtime: dict[str, Any],
    ) -> AgentState:
        state: AgentState = {
            "payload": payload,
            "deterministic": deterministic,
            "tool_trace": [],
            "llm_runtime": llm_runtime,
            "final_resolution": None,
            "error": None,
        }
        state.update(self._prepare_node(state))

        for _ in range(self.max_steps):
            state.update(self._assistant_node(state))
            if self._route_after_assistant(state) == "finalize":
                break
            state.update(self._tools_node(state))
            if self._route_after_tools(state) == "finalize":
                break

        return state

    def _prepare_node(self, state: AgentState) -> AgentState:
        payload = state["payload"]
        deterministic = state["deterministic"]
        query_text = deterministic.get("query_text") or ""
        facts = deterministic.get("facts") or self.search_engine.extract_facts(payload, query_text)
        form_context = deterministic.get("form_context") or self.search_engine.build_form_context(payload)
        messages = [
            {"role": "system", "content": self._system_prompt()},
            {
                "role": "user",
                "content": self._user_prompt(
                    payload=payload,
                    query_text=query_text,
                    form_context=form_context,
                    facts=facts,
                    deterministic=deterministic,
                ),
            },
        ]
        return {
            "query_text": query_text,
            "form_context": form_context,
            "facts": facts,
            "messages": messages,
        }

    def _assistant_node(self, state: AgentState) -> AgentState:
        try:
            response_message, llm_runtime = self._chat(state["messages"], state.get("llm_runtime") or {})
            update: AgentState = {
                "messages": [*state["messages"], response_message],
                "llm_runtime": llm_runtime,
            }
            parsed_tool_call = self._parse_inline_tool_call(response_message)
            if parsed_tool_call and not response_message.get("tool_calls"):
                response_message["tool_calls"] = [
                    {
                        "function": {
                            "name": parsed_tool_call["name"],
                            "arguments": parsed_tool_call["arguments"],
                        }
                    }
                ]
            return update
        except Exception as exc:
            return {"error": str(exc), "llm_runtime": state.get("llm_runtime") or {}}

    def _tools_node(self, state: AgentState) -> AgentState:
        messages = list(state["messages"])
        tool_trace = list(state.get("tool_trace", []))
        final_resolution = state.get("final_resolution")

        assistant_message = messages[-1]
        tool_calls = assistant_message.get("tool_calls") or []

        for call in tool_calls:
            function = call.get("function", {})
            name = function.get("name")
            arguments = function.get("arguments", {})
            if isinstance(arguments, str):
                arguments = json.loads(arguments or "{}")

            result = self._execute_tool(name, arguments, state)
            tool_trace.append({"tool": name, "arguments": arguments, "result": result})

            if name == "submit_resolution":
                final_resolution = result
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps({"accepted": True}, ensure_ascii=False),
                    }
                )
            else:
                messages.append(
                    {
                        "role": "tool",
                        "tool_name": name,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return {
            "messages": messages,
            "tool_trace": tool_trace,
            "final_resolution": final_resolution or self._auto_resolution_from_tools(tool_trace, state),
        }

    def _finalize_node(self, state: AgentState) -> AgentState:
        return state

    def _route_after_assistant(self, state: AgentState) -> str:
        if state.get("error"):
            return "finalize"
        last_message = state["messages"][-1]
        return "tools" if last_message.get("tool_calls") else "finalize"

    def _route_after_tools(self, state: AgentState) -> str:
        return "finalize" if state.get("final_resolution") else "assistant"

    def _chat(
        self,
        messages: list[dict[str, Any]],
        llm_runtime: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        runtime = dict(llm_runtime)
        candidate_order = self._provider_attempt_order(runtime)
        trace = list(runtime.get("provider_trace", []))
        last_error: Exception | None = None

        for provider in candidate_order:
            try:
                if provider == "groq":
                    message = self._chat_with_groq(messages)
                elif provider == "ollama":
                    message = self._chat_with_ollama(messages)
                else:
                    raise RuntimeError(f"Unsupported provider: {provider}")

                trace.append(
                    {
                        "provider": provider,
                        "status": "ok",
                        "model": self._model_for_provider(provider),
                    }
                )
                runtime["active_provider"] = provider
                runtime["active_model"] = self._model_for_provider(provider)
                runtime["provider_trace"] = trace
                return message, runtime
            except Exception as exc:
                last_error = exc
                trace.append(
                    {
                        "provider": provider,
                        "status": "error",
                        "model": self._model_for_provider(provider),
                        "error": str(exc),
                    }
                )
                runtime["provider_trace"] = trace
                runtime["last_error"] = str(exc)

        providers_text = ", ".join(candidate_order) or "none"
        raise RuntimeError(f"All configured LLM providers failed ({providers_text}). Last error: {last_error}")

    def _chat_with_groq(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set.")
        if not GROQ_AVAILABLE or Groq is None:
            raise RuntimeError("The groq Python package is not installed.")

        client = Groq(timeout=self.timeout_seconds, max_retries=0)
        completion = client.chat.completions.create(
            model=self.groq_model,
            messages=self._convert_messages_for_groq(messages),
            temperature=self.groq_temperature,
            max_completion_tokens=self.groq_max_completion_tokens,
            top_p=self.groq_top_p,
            stream=True,
            stop=None,
        )

        chunks: list[str] = []
        for chunk in completion:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            text = delta.content or ""
            if text:
                chunks.append(text)

        content = "".join(chunks).strip()
        if not content:
            raise RuntimeError("Groq returned an empty response.")

        return {"role": "assistant", "content": content}

    def _chat_with_ollama(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        body = {
            "model": self._active_ollama_model_name(),
            "messages": messages,
            "tools": self._tool_schemas(),
            "stream": False,
            "keep_alive": "30m",
            "options": {"temperature": 0},
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(f"{self.ollama_host}/api/chat", json=body)
            response.raise_for_status()
            data = response.json()
        return data["message"]

    def _select_rate_entry(
        self,
        payload: dict[str, Any],
        deterministic: dict[str, Any],
        llm_runtime: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Ask the LLM to choose the single correct rate clause for the resolved
        heading by reading the competing legal descriptions and their conditions."""
        candidates = deterministic.get("candidates") or []
        rates = deterministic.get("rates") or []
        primary = candidates[0]

        context = self.search_engine.get_service_context(primary["node_code"]) or {}
        note_text = (context.get("note_text") or "")[:4000]

        options = [
            {
                "rate_entry_id": rate.get("rate_entry_id"),
                "serial_no": rate.get("serial_no"),
                "clause_code": rate.get("clause_code"),
                "scope_level": rate.get("scope_level"),
                "service_description": rate.get("service_description"),
                "cgst_rate": rate.get("cgst_rate"),
                "sgst_utgst_rate": rate.get("sgst_utgst_rate"),
                "igst_rate": rate.get("igst_rate"),
                "condition_text": rate.get("condition_text"),
                "discriminator": {
                    "key": rate.get("discriminator_key"),
                    "operator": rate.get("discriminator_operator"),
                    "value": rate.get("discriminator_value"),
                },
            }
            for rate in rates
        ]

        user_payload = {
            "user_service": {
                "description": (payload.get("service", {}) or {}).get("description", ""),
                "notes": payload.get("notes", ""),
                "classification": payload.get("classification", {}),
                "professional": payload.get("professional", {}),
            },
            "known_facts": deterministic.get("facts", {}),
            "resolved_service_code": {
                "service_code": primary.get("node_code"),
                "service_name": primary.get("node_name"),
                "heading_code": primary.get("heading_code"),
                "heading_name": primary.get("heading_name"),
                "official_notes": note_text,
            },
            "candidate_rate_rows": options,
        }

        messages = [
            {"role": "system", "content": self._rate_selection_system_prompt()},
            {
                "role": "user",
                "content": (
                    "Choose the single correct GST rate row for this service.\n\n"
                    f"{json.dumps(user_payload, ensure_ascii=False, indent=2)}\n\n"
                    'Return ONLY strict JSON: {"rate_entry_id": "...", "confidence": '
                    '"high|medium|low", "reason": "...", "missing_facts": ["..."], '
                    '"follow_up_question": "..."}'
                ),
            },
        ]

        content, provider, model = self._llm_complete(messages, llm_runtime)
        decision = self._extract_json_object(content)
        if not decision or not isinstance(decision, dict):
            return None
        decision["provider"] = provider
        decision["model"] = model
        return decision

    def _rate_selection_system_prompt(self) -> str:
        return (
            "You are an expert Indian GST rate classifier. "
            "A service has already been mapped to the correct SAC service code and heading. "
            "Your only job is to pick the ONE rate row, from the supplied candidate list, whose "
            "legal service_description and conditions best fit the user's actual service. "
            "Multiple rows share the same heading but carry different rates and conditions. "
            "Rules: "
            "(1) Read each candidate's service_description and condition_text carefully. "
            "(2) A row worded as a residual catch-all (e.g. 'other than (i) and (ia) above') is the "
            "default when no more specific row clearly applies. "
            "(3) Only choose a specific carve-out row when the user's service genuinely matches its wording. "
            "(4) Use condition_text and discriminator facts to decide; if a deciding fact is missing, "
            "still pick the most likely row, list the missing facts, and ask one short follow_up_question. "
            "(5) You must pick a rate_entry_id that exists in candidate_rate_rows. "
            "(6) Do not invent tax rates or rules. "
            "Respond with strict JSON only, no prose, no markdown."
        )

    def _llm_complete(
        self,
        messages: list[dict[str, Any]],
        llm_runtime: dict[str, Any],
    ) -> tuple[str, str | None, str | None]:
        """Run a plain (no tool-calling) completion across the configured providers."""
        last_error: Exception | None = None
        for provider in self._provider_attempt_order(llm_runtime):
            try:
                if provider == "groq":
                    message = self._chat_with_groq(messages)
                    return message.get("content", ""), provider, self._model_for_provider("groq")
                if provider == "ollama":
                    body = {
                        "model": self._active_ollama_model_name(),
                        "messages": messages,
                        "stream": False,
                        "keep_alive": "30m",
                        "options": {"temperature": 0},
                    }
                    with httpx.Client(timeout=self.timeout_seconds) as client:
                        response = client.post(f"{self.ollama_host}/api/chat", json=body)
                        response.raise_for_status()
                        data = response.json()
                    return data["message"].get("content", ""), provider, self._model_for_provider("ollama")
            except Exception as exc:
                last_error = exc
        raise RuntimeError(f"No LLM provider could complete the request. Last error: {last_error}")

    def _extract_json_object(self, content: str) -> dict[str, Any] | None:
        text = (content or "").strip()
        if not text:
            return None
        text = text.replace("```json", "```")
        if "```" in text:
            parts = text.split("```")
            if len(parts) >= 3:
                text = parts[1].strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None

    def _execute_tool(self, name: str, arguments: dict[str, Any], state: AgentState) -> dict[str, Any]:
        alias_map = {
            "search_rate_entries": "find_applicable_rate_entries",
            "get_rate_entries_for_service_code": "find_applicable_rate_entries",
        }
        name = alias_map.get(name, name)

        if name == "search_service_codes":
            return {
                "candidates": self.search_engine.search_candidates(
                    arguments.get("query", state.get("query_text", "")),
                    section_code=arguments.get("section_code"),
                    known_code=arguments.get("known_code"),
                    top_k=int(arguments.get("top_k", 5)),
                )
            }
        if name == "get_service_code_context":
            return self.search_engine.get_service_context(arguments["node_code"]) or {"error": "Not found"}
        if name == "get_heading_rate_options":
            rates = self.search_engine.get_rate_options(arguments["heading_code"])
            return {"heading_code": arguments["heading_code"], "rates": rates}
        if name == "find_applicable_rate_entries":
            service_code = arguments.get("service_code")
            query_text = arguments.get("query_text") or state.get("query_text", "")
            facts = arguments.get("facts") or state.get("facts", {})
            context = self.search_engine.get_service_context(service_code) if service_code else None
            if not context:
                return {"error": "Unknown service_code"}
            rates = self.search_engine.get_rate_options(context["heading_code"])
            return {
                "service_code": service_code,
                "heading_code": context["heading_code"],
                "ranked_rates": self.search_engine.evaluate_rate_options(
                    query_text, rates, facts, context.get("note_text", "")
                ),
            }
        if name == "evaluate_heading_rates":
            heading_code = arguments["heading_code"]
            query_text = arguments.get("query_text") or state.get("query_text", "")
            facts = arguments.get("facts") or state.get("facts", {})
            rates = self.search_engine.get_rate_options(heading_code)
            return {
                "heading_code": heading_code,
                "ranked_rates": self.search_engine.evaluate_rate_options(query_text, rates, facts),
            }
        if name == "submit_resolution":
            return {
                "service_code": arguments.get("service_code"),
                "heading_code": arguments.get("heading_code"),
                "rate_entry_id": arguments.get("rate_entry_id"),
                "confidence": arguments.get("confidence", "medium"),
                "summary": arguments.get("summary", ""),
                "missing_facts": arguments.get("missing_facts", []) or [],
                "follow_up_question": arguments.get("follow_up_question", ""),
            }
        return {"error": f"Unknown tool: {name}"}

    def _compose_response(
        self,
        deterministic: dict[str, Any],
        state: AgentState,
        orchestration: str,
        health: dict[str, Any],
    ) -> dict[str, Any]:
        result = dict(deterministic)
        llm_runtime = state.get("llm_runtime") or {}
        active_provider = llm_runtime.get("active_provider")
        active_model = llm_runtime.get("active_model") or self._model_for_provider(active_provider, health.get("ollama"))

        result["engine_mode"] = "llm_tool_calling"
        result["orchestration"] = orchestration
        result["agent"] = {
            "enabled": True,
            "provider": active_provider,
            "model": active_model,
            "langgraph_available": LANGGRAPH_AVAILABLE,
            "tool_trace": state.get("tool_trace", []),
            "provider_trace": llm_runtime.get("provider_trace", []),
            "error": state.get("error"),
            "final_resolution": state.get("final_resolution"),
            "health": health,
        }

        final_resolution = state.get("final_resolution")
        if not final_resolution:
            reason = state.get("error") or llm_runtime.get("last_error") or "The LLM agent could not finalize a resolution."
            return self._deterministic_fallback_response(
                result,
                reason=reason,
                health=health,
                llm_runtime=llm_runtime,
                tool_trace=state.get("tool_trace", []),
            )

        merged = self._merge_agent_resolution(result, final_resolution)
        merged["agent"]["summary"] = final_resolution.get("summary", "")
        merged["agent"]["confidence"] = final_resolution.get("confidence", "medium")
        merged["agent"]["follow_up_question"] = final_resolution.get("follow_up_question", "")
        return merged

    def _merge_agent_resolution(
        self,
        baseline: dict[str, Any],
        resolution: dict[str, Any],
    ) -> dict[str, Any]:
        service_code = resolution.get("service_code")
        rate_entry_id = resolution.get("rate_entry_id")
        chosen_candidate = next((item for item in baseline.get("candidates", []) if item["node_code"] == service_code), None)
        if not chosen_candidate and service_code:
            context = self.search_engine.get_service_context(service_code)
            if context:
                chosen_candidate = {
                    "node_code": context["node_code"],
                    "node_name": context["node_name"],
                    "heading_code": context["heading_code"],
                    "heading_name": context["heading_name"],
                    "section_code": context["section_code"],
                    "score": 0.0,
                    "score_source": "agent_selected",
                    "note_count": context["note_count"],
                }

        if chosen_candidate:
            baseline["candidates"] = [
                chosen_candidate,
                *[item for item in baseline.get("candidates", []) if item["node_code"] != chosen_candidate["node_code"]],
            ]

        chosen_rate = next((item for item in baseline.get("rates", []) if item["rate_entry_id"] == rate_entry_id), None)
        heading_code = resolution.get("heading_code") or (chosen_candidate or {}).get("heading_code")
        if not chosen_rate and heading_code:
            rates = self.search_engine.get_rate_options(heading_code)
            for rate in rates:
                if rate["rate_entry_id"] == rate_entry_id:
                    ranked = self.search_engine.evaluate_rate_options(
                        baseline.get("query_text", ""),
                        [rate],
                        baseline.get("facts", {}),
                    )
                    chosen_rate = ranked[0] if ranked else None
                    break

        if chosen_candidate and chosen_rate:
            baseline["recommended_result"] = {
                "service_code": chosen_candidate["node_code"],
                "service_name": chosen_candidate["node_name"],
                "heading_code": chosen_candidate["heading_code"],
                "heading_name": chosen_candidate["heading_name"],
                "rate_entry_id": chosen_rate["rate_entry_id"],
                "business_key": chosen_rate.get("business_key"),
                "serial_no": chosen_rate.get("serial_no"),
                "clause_code": chosen_rate.get("clause_code"),
                "igst_rate": chosen_rate.get("igst_rate"),
                "cgst_rate": chosen_rate.get("cgst_rate"),
                "sgst_utgst_rate": chosen_rate.get("sgst_utgst_rate"),
                "match_status": "needs_more_info" if resolution.get("missing_facts") else "match",
                "missing_facts": resolution.get("missing_facts", []),
                "compliance_summary": chosen_rate.get("compliance_summary"),
                "service_description": chosen_rate.get("service_description"),
                "condition_text": chosen_rate.get("condition_text"),
            }

        baseline["missing_facts"] = resolution.get("missing_facts", [])
        baseline["status"] = "needs_more_info" if baseline["missing_facts"] else "resolved"
        return baseline

    def _system_prompt(self) -> str:
        return (
            "You are an Indian GST SAC resolution agent. "
            "You are helping build a local AI-enabled SAC classification and GST compliance system for India's service-tax/GST workflow. "
            "The user fills an intake form, the system searches a PostgreSQL SAC database, and your job is to resolve the best service code and rate row. "
            "Use the database tools to verify service codes, headings, and applicable rate entries. "
            "Treat tool outputs as authoritative and the deterministic baseline as only a weak hint. "
            "Do not invent tax rules. "
            "You must not answer in prose before using at least one database tool. "
            "Start with search_service_codes unless a known service code is already present. "
            "After checking the relevant database tools, call submit_resolution exactly once. "
            "If the model interface does not support native tool calls, respond with only a JSON object like "
            '{"name":"search_service_codes","parameters":{"query":"..."}} with no extra prose. '
            "After each tool result, either call the next tool the same way or call submit_resolution. "
            "If the form is missing a key discriminator, include it in missing_facts and ask one concise follow_up_question."
        )

    def _user_prompt(
        self,
        *,
        payload: dict[str, Any],
        query_text: str,
        form_context: dict[str, Any],
        facts: dict[str, Any],
        deterministic: dict[str, Any],
    ) -> str:
        compact_baseline = {
            "status": deterministic.get("status"),
            "query_text": deterministic.get("query_text"),
            "top_candidates": deterministic.get("candidates", [])[:3],
            "missing_facts": deterministic.get("missing_facts", []),
        }
        return (
            "Resolve this SAC lookup using tools.\n\n"
            f"Project context:\n{json.dumps(self._project_context(), ensure_ascii=False, indent=2)}\n\n"
            f"Form payload:\n{json.dumps(payload, ensure_ascii=False, indent=2)}\n\n"
            f"Normalized form context:\n{json.dumps(form_context, ensure_ascii=False, indent=2)}\n\n"
            f"Known facts extracted from the form:\n{json.dumps(facts, ensure_ascii=False, indent=2)}\n\n"
            f"Search query text:\n{query_text}\n\n"
            "Lightweight heuristic hints to verify with tools:\n"
            f"{json.dumps(compact_baseline, ensure_ascii=False, indent=2)}"
        )

    def _pick_model(self, available_models: list[str]) -> str | None:
        if not available_models:
            return None
        preferred = [
            self.model,
            "qwen3.5:9b",
            "qwen3",
            "llama3.1:8b-instruct-q4_K_M",
            "llama3.2:latest",
            "qwen2.5:7b",
            "llama3.1:8b",
            "llama3.1",
            "deepseek-r1:7b",
        ]
        for candidate in preferred:
            if candidate in available_models:
                return candidate
        return available_models[0]

    def _project_context(self) -> dict[str, Any]:
        return {
            "goal": "Resolve SAC service code, GST rate row, and compliance flags from a structured intake form.",
            "database": {
                "engine": "PostgreSQL",
                "database_name": "postgresql",
                "schema": "sac",
                "core_tables": [
                    "service_codes",
                    "service_code_notes",
                    "rate_entries",
                    "rate_condition_groups",
                    "rate_scopes",
                ],
            },
            "matching_strategy": [
                "Find likely 6-digit service codes from the form description.",
                "Resolve the parent 4-digit heading.",
                "Fetch active rate rows for that heading.",
                "Apply discriminator facts from the form to choose the correct rate row.",
            ],
            "important_discriminators": [
                "premises_category",
                "accommodation_tariff_per_unit_per_day",
                "supplier_category",
                "service_type",
                "transport_mode",
                "travel_class",
                "gta_opts_to_pay_gst",
                "fuel_included_in_fare",
            ],
            "tooling_expectation": "Use the database tools before finalizing the answer.",
        }

    def _auto_resolution_from_tools(self, tool_trace: list[dict[str, Any]], state: AgentState) -> dict[str, Any] | None:
        service_code = self._infer_service_code_from_trace(tool_trace)

        for item in reversed(tool_trace):
            result = item.get("result") or {}
            ranked_rates = result.get("ranked_rates") or []
            if not ranked_rates:
                rates = result.get("rates") or []
                heading_code = result.get("heading_code")
                if rates and heading_code:
                    ranked_rates = self.search_engine.evaluate_rate_options(
                        state.get("query_text", ""),
                        rates,
                        state.get("facts", {}),
                    )
            if ranked_rates:
                top = ranked_rates[0]
                return {
                    "service_code": result.get("service_code") or service_code,
                    "heading_code": result.get("heading_code") or top.get("scope_code"),
                    "rate_entry_id": top.get("rate_entry_id"),
                    "confidence": "high" if top.get("match_status") == "match" else "medium",
                    "summary": top.get("service_description", ""),
                    "missing_facts": top.get("missing_facts", []) or [],
                    "follow_up_question": "",
                }
        return None

    def _infer_service_code_from_trace(self, tool_trace: list[dict[str, Any]]) -> str | None:
        for item in reversed(tool_trace):
            arguments = item.get("arguments") or {}
            if arguments.get("service_code"):
                return arguments.get("service_code")
            result = item.get("result") or {}
            if result.get("service_code"):
                return result.get("service_code")
            candidates = result.get("candidates") or []
            if candidates:
                return candidates[0].get("node_code")
        return None

    def _parse_inline_tool_call(self, message: dict[str, Any]) -> dict[str, Any] | None:
        content = (message.get("content") or "").strip()
        if not content:
            return None

        content = content.replace("```json", "```")
        payload_text = content
        if "```" in content:
            parts = content.split("```")
            if len(parts) >= 3:
                payload_text = parts[1].strip()

        try:
            payload = json.loads(payload_text)
        except json.JSONDecodeError:
            start = payload_text.find("{")
            end = payload_text.rfind("}")
            if start == -1 or end == -1 or end <= start:
                return None
            try:
                payload = json.loads(payload_text[start : end + 1])
            except json.JSONDecodeError:
                return None

        name = payload.get("name")
        if not name:
            return None

        parameters = payload.get("parameters") or {}
        if not isinstance(parameters, dict):
            return None
        return {"name": name, "arguments": parameters}

    def _tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_service_codes",
                    "description": "Search the SAC service-code corpus for likely 6-digit service codes.",
                    "parameters": {
                        "type": "object",
                        "required": ["query"],
                        "properties": {
                            "query": {"type": "string", "description": "Natural-language service description."},
                            "section_code": {"type": "string", "description": "Optional chapter 99 section code."},
                            "known_code": {"type": "string", "description": "Known 6-digit code when supplied."},
                            "top_k": {"type": "integer", "description": "How many candidates to return."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_service_code_context",
                    "description": "Fetch notes and heading context for a selected service code.",
                    "parameters": {
                        "type": "object",
                        "required": ["node_code"],
                        "properties": {
                            "node_code": {"type": "string", "description": "A 6-digit SAC service code."}
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_heading_rate_options",
                    "description": "Fetch all active rate rows that apply to a heading.",
                    "parameters": {
                        "type": "object",
                        "required": ["heading_code"],
                        "properties": {
                            "heading_code": {"type": "string", "description": "A 4-digit SAC heading code."}
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_applicable_rate_entries",
                    "description": "Resolve and rank rate rows for a chosen 6-digit service code using the current facts.",
                    "parameters": {
                        "type": "object",
                        "required": ["service_code"],
                        "properties": {
                            "service_code": {"type": "string", "description": "Chosen 6-digit SAC service code."},
                            "query_text": {"type": "string", "description": "Current search text."},
                            "facts": {
                                "type": "object",
                                "description": "Known discriminator facts such as premises_category or travel_class.",
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "evaluate_heading_rates",
                    "description": "Rank heading rate rows against the current query and known discriminator facts.",
                    "parameters": {
                        "type": "object",
                        "required": ["heading_code"],
                        "properties": {
                            "heading_code": {"type": "string", "description": "A 4-digit SAC heading code."},
                            "query_text": {"type": "string", "description": "Search text for semantic ranking."},
                            "facts": {
                                "type": "object",
                                "description": "Known discriminator facts such as premises_category or travel_class.",
                            },
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "submit_resolution",
                    "description": "Submit the final structured SAC resolution after checking the tools.",
                    "parameters": {
                        "type": "object",
                        "required": ["service_code", "heading_code", "rate_entry_id", "summary", "confidence"],
                        "properties": {
                            "service_code": {"type": "string", "description": "Chosen 6-digit SAC code."},
                            "heading_code": {"type": "string", "description": "Chosen 4-digit heading code."},
                            "rate_entry_id": {"type": "string", "description": "Chosen rate entry id."},
                            "summary": {"type": "string", "description": "Short explanation for the resolution."},
                            "confidence": {
                                "type": "string",
                                "enum": ["high", "medium", "low"],
                                "description": "Confidence after checking the tools.",
                            },
                            "missing_facts": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Discriminator facts still needed for certainty.",
                            },
                            "follow_up_question": {
                                "type": "string",
                                "description": "Single best follow-up question when facts are missing.",
                            },
                        },
                    },
                },
            },
        ]

    def _build_llm_runtime(self, health: dict[str, Any]) -> dict[str, Any]:
        provider_order = list(health.get("preferred_provider_order") or [])
        if not provider_order:
            groq = health.get("groq") or {}
            ollama = health.get("ollama") or {}
            if groq.get("configured") and groq.get("client_available"):
                provider_order.append("groq")
            if ollama.get("ollama_server_reachable") and ollama.get("active_model"):
                provider_order.append("ollama")

        return {
            "provider_order": provider_order,
            "active_provider": None,
            "active_model": None,
            "provider_trace": [],
            "last_error": None,
        }

    def _deterministic_fallback_response(
        self,
        baseline: dict[str, Any],
        *,
        reason: str,
        health: dict[str, Any],
        llm_runtime: dict[str, Any],
        tool_trace: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        response = dict(baseline)
        response["engine_mode"] = "deterministic_fallback"
        response["orchestration"] = "deterministic_only"
        response["agent"] = {
            "enabled": False,
            "reason": reason,
            "provider": llm_runtime.get("active_provider"),
            "model": llm_runtime.get("active_model"),
            "langgraph_available": LANGGRAPH_AVAILABLE,
            "provider_trace": llm_runtime.get("provider_trace", []),
            "tool_trace": tool_trace or [],
            "health": health,
        }
        return response

    def _provider_attempt_order(self, runtime: dict[str, Any]) -> list[str]:
        configured = list(runtime.get("provider_order") or [])
        active = runtime.get("active_provider")
        if not active:
            return configured
        return [active, *[provider for provider in configured if provider != active]]

    def _convert_messages_for_groq(self, messages: list[dict[str, Any]]) -> list[dict[str, str]]:
        groq_messages: list[dict[str, str]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content") or ""

            if role in {"system", "user", "assistant"}:
                groq_messages.append({"role": role, "content": str(content)})
                continue

            if role == "tool":
                tool_name = message.get("tool_name") or "tool"
                groq_messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Tool result from {tool_name}:\n{content}\n\n"
                            "Decide the next tool call or submit_resolution. "
                            "Return only the JSON tool-call object."
                        ),
                    }
                )

        return groq_messages

    def _groq_health(self) -> dict[str, Any]:
        configured = bool(self.groq_api_key)
        return {
            "configured": configured,
            "client_available": GROQ_AVAILABLE,
            "model": self.groq_model,
            "using_env_var": "GROQ_API_KEY" if configured else None,
            "status": "ready" if configured and GROQ_AVAILABLE else "not_ready",
        }

    def _ollama_health(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get(f"{self.ollama_host}/api/tags")
                response.raise_for_status()
                payload = response.json()
            available_models = [item.get("name") for item in payload.get("models", []) if item.get("name")]
            active_model = self._pick_model(available_models)
            return {
                "ollama_server_reachable": True,
                "model": self.model,
                "active_model": active_model,
                "available_models": available_models,
                "ollama_host": self.ollama_host,
            }
        except Exception as exc:
            return {
                "ollama_server_reachable": False,
                "model": self.model,
                "active_model": None,
                "available_models": [],
                "ollama_host": self.ollama_host,
                "error": str(exc),
            }

    def _active_ollama_model_name(self) -> str:
        health = self._ollama_health()
        return health.get("active_model") or self.model

    def _model_for_provider(
        self,
        provider: str | None,
        ollama_health: dict[str, Any] | None = None,
    ) -> str | None:
        if provider == "groq":
            return self.groq_model
        if provider == "ollama":
            return (ollama_health or {}).get("active_model") or self.model
        return None
