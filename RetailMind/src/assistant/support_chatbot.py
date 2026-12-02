"""Support chatbot that answers questions from the knowledge base and conversation history."""

from __future__ import annotations

from typing import Any

from .conversation_manager import ConversationManager
from .knowledge_retriever import KnowledgeRetriever
from .llm_client import LLMClient
from .prompt_templates import build_support_prompt


class SupportChatbot:
    """Answer customer support questions with grounded retrieval and optional LLM generation."""

    def __init__(
        self,
        knowledge_retriever: KnowledgeRetriever | None = None,
        llm_client: LLMClient | None = None,
        conversation_manager: ConversationManager | None = None,
        tts_service=None,
        product_search=None,
        rag_assistant=None,
        index_dir=None,
        lookup_service=None,
        tool_agent=None,
        orchestrator=None,
        local_lora_client=None,
    ) -> None:
        # The legacy loader can create sample files; never initialize it in default RAG mode.
        self.knowledge_retriever = knowledge_retriever
        self.llm_client = llm_client if llm_client is not None else LLMClient()
        self.conversation_manager = conversation_manager if conversation_manager is not None else ConversationManager()
        self.tts_service = tts_service
        self.product_search = product_search
        self.rag_assistant = rag_assistant
        self.index_dir = index_dir
        self.lookup_service = lookup_service
        self.tool_agent = tool_agent
        self.orchestrator = orchestrator
        self.local_lora_client = local_lora_client
        self.local_rag_assistant = None

    def answer_question(self, question: str, use_llm: bool = False, session_id: str | None = None,
                        speak: bool = False, audio_output_dir=None, *, mode="rag", top_k=3, filters=None) -> dict[str, Any]:
        """Day 19 defaults to RAG. use_llm is retained for explicit legacy mode only."""
        if mode not in ("rag", "retrieval_only", "legacy", "agent", "orchestration", "local_lora"):
            raise ValueError("mode must be rag, retrieval_only, legacy, agent, orchestration or local_lora.")
        if not isinstance(question, str) or not question.strip() or len(question) > 4000:
            raise ValueError("Question must contain 1–4000 characters.")
        if mode == "legacy":
            result = self._answer_legacy_question(question, use_llm=use_llm, session_id=session_id,
                                                   speak=speak, audio_output_dir=audio_output_dir)
            result.update(mode="legacy", status="legacy_answer", semantic_support_verified=False)
            return result
        if session_id is not None and self.conversation_manager.session_id != session_id:
            self.conversation_manager = ConversationManager(session_id=session_id, storage_path=self.conversation_manager.storage_path)
        if self.rag_assistant is None:
            from src.rag.grounded_qa import GroundedQA
            self.rag_assistant = GroundedQA(index_dir=self.index_dir, llm_client=self.llm_client)
        if mode == "local_lora":
            if self.local_lora_client is None:
                raise ValueError('Explicitly configure a LocalLoRAClient for experimental local_lora mode.')
            if self.local_rag_assistant is None:
                from src.rag.grounded_qa import GroundedQA
                base = self.rag_assistant
                self.local_rag_assistant = GroundedQA(index_dir=base.index_dir, knowledge_base=base.knowledge_base,
                    llm_client=self.local_lora_client, local_files_only=base.local_files_only,
                    device=base.device, retrieval_strategy=base.retrieval_strategy,
                    max_output_tokens=256, context_bytes=4000, input_budget=4096)
            result = self.local_rag_assistant.answer(question, top_k=top_k, filters=filters,
                history=self.conversation_manager.get_history())
            result.update(mode='local_lora', execution='experimental_local_adapter_with_existing_rag')
        elif mode == "orchestration":
            if self.orchestrator is None:
                from src.agents.orchestrator import SupportWorkflow
                from src.agents.lookups import LookupService
                self.orchestrator = SupportWorkflow(self.lookup_service or LookupService(), self.rag_assistant,
                                                    llm_client=self.llm_client)
            result = self.orchestrator.answer(question, history=self.conversation_manager.get_history(),
                                              session_id=self.conversation_manager.session_id)
        elif mode == "agent":
            if self.tool_agent is None:
                from src.agents.support_agent import SupportToolAgent
                from src.agents.lookups import LookupService
                self.tool_agent = SupportToolAgent(self.lookup_service or LookupService(), self.rag_assistant,
                                                  llm_client=self.llm_client)
            result = self.tool_agent.answer(question, history=self.conversation_manager.get_history())
        else:
            result = self.rag_assistant.answer(question, top_k=top_k, filters=filters,
                history=self.conversation_manager.get_history(), retrieval_only=mode == "retrieval_only")
        self.conversation_manager.add_user_message(question)
        self.conversation_manager.add_assistant_message(result["answer"])
        result.update(session_id=self.conversation_manager.session_id,
                      history_length=len(self.conversation_manager.get_history()))
        # Only validated answers and the canonical abstention can be spoken in RAG mode.
        if speak and result["status"] not in ("answered", "insufficient_evidence", "clarification_required",
                                              "completed", "completed_with_unavailable", "partial_complete"):
            result["voice"] = {"status": "skipped", "reason": "No validated answer or evidence abstention to speak."}
            return result
        return self._with_voice(result, speak, audio_output_dir)

    def _answer_legacy_question(self, question: str, use_llm: bool = False, session_id: str | None = None,
                                speak: bool = False, audio_output_dir=None) -> dict[str, Any]:
        if session_id is not None and self.conversation_manager.session_id != session_id:
            self.conversation_manager = ConversationManager(session_id=session_id, storage_path=self.conversation_manager.storage_path)

        if self.knowledge_retriever is None:
            self.knowledge_retriever = KnowledgeRetriever()
        context = self.knowledge_retriever.retrieve_knowledge(question, limit=3)
        knowledge_context = "\n".join(
            [
                *[
                    f"Product: {product.get('name', 'Unknown')} | Category: {product.get('category', 'Unknown')} | Details: {product.get('return_policy', '')} {product.get('shipping_policy', '')} {product.get('warranty', '')}"
                    for product in context.get("products", [])
                ],
                *[f"Policy: {match['sentence']}" for match in context.get("policy_matches", [])],
            ]
        )
        if not knowledge_context.strip():
            knowledge_context = "No direct product or policy match was found in the local knowledge base."

        history = self.conversation_manager.get_history()
        self.conversation_manager.add_user_message(question)

        if use_llm and self.llm_client.is_configured():
            try:
                answer = self.llm_client.generate(
                    build_support_prompt(question, history, knowledge_context),
                    system_prompt="You are a RetailMind support assistant. Answer from the provided knowledge base only.",
                    temperature=0.2,
                    max_tokens=250,
                )
            except RuntimeError:
                answer = self._grounded_answer(question, knowledge_context)
        else:
            answer = self._grounded_answer(question, knowledge_context)

        self.conversation_manager.add_assistant_message(answer)
        response = {
            "question": question,
            "answer": answer,
            "session_id": self.conversation_manager.session_id,
            "knowledge_sources": {"products": context.get("products", []), "policy_matches": context.get("policy_matches", [])},
            "history_length": len(self.conversation_manager.get_history()),
        }
        return self._with_voice(response, speak, audio_output_dir)

    def _with_voice(self, response, speak, output_dir):
        if speak:
            from .tts import TTSService, attach_voice
            if self.tts_service is None:
                self.tts_service = TTSService()
            return attach_voice(response, self.tts_service, output_dir)
        return response

    def search_products(self, *, text=None, image=None, top_k=5, image_weight=1.0,
                        speak=False, audio_output_dir=None):
        """Explicit catalog intent keeps existing policy-question routing unchanged."""
        if self.product_search is None:
            raise ValueError("Configure ProductSearch with a prepared Day 17 index first.")
        products = self.product_search.search(text=text, image=image, top_k=top_k, image_weight=image_weight)
        question = text if text is not None else f"Find products similar to image: {image}"
        answer = "Catalog matches: " + "; ".join(f"{p['product_id']}: {p['name']}" for p in products)
        if not products:
            answer = "No catalog matches were returned."
        self.conversation_manager.add_user_message(question)
        self.conversation_manager.add_assistant_message(answer)
        response = {"question": question, "answer": answer, "products": products,
                    "search_settings": {"query_type": "text" if text is not None else "image",
                                        "top_k": top_k, "image_weight": image_weight},
                    "session_id": self.conversation_manager.session_id,
                    "history_length": len(self.conversation_manager.get_history()),
                    "score_notice": "Cosine similarity ranks matches; it is not a probability or guaranteed product identification."}
        return self._with_voice(response, speak, audio_output_dir)

    def _grounded_answer(self, question: str, knowledge_context: str) -> str:
        lower_question = question.lower()
        if "return" in lower_question or "refund" in lower_question:
            if "30 days" in knowledge_context or "14 days" in knowledge_context:
                return "Our return window is up to 30 days for unopened items and 14 days for defective or damaged products. Approved refunds are issued within 5-7 business days after return inspection."
        if "shipping" in lower_question or "delivery" in lower_question:
            return "Standard shipping takes 3-5 business days, while expedited delivery is available at checkout depending on the order and destination."
        if "support" in lower_question or "contact" in lower_question:
            return "Customers can contact support@retailmind.example for missing shipments, order changes, or product support questions."
        if "warranty" in lower_question:
            return "Eligible products include a 12-month limited hardware warranty on the Smart Speaker and a 6-month warranty on the Fitness Tracker."
        if not knowledge_context or "No direct product" in knowledge_context:
            return "I could not find enough grounding for that question in the local knowledge base. Please rephrase the question or provide more product details."
        return "The local knowledge base confirms the product and support policies described above, but the exact detail requested is not covered enough to answer confidently."

    def start_new_chat(self, session_id: str | None = None) -> "SupportChatbot":
        new_session = session_id or f"session-{abs(hash(self.conversation_manager.session_id))}"
        self.conversation_manager = ConversationManager(session_id=new_session)
        self.conversation_manager.clear()
        return self

    def clear_chat_history(self) -> None:
        self.conversation_manager.clear()
