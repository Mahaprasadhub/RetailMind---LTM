"""Mock function calls, real lookup services/LangChain tools, no external API calls."""
import copy
import csv
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

from src.agents.transactions import identifier, prepare_transactions, load_prepared
from src.agents.lookups import LookupService
from src.agents.scenarios import ScriptedClient, FixtureRag, create_fixture, evaluate_scenarios
from src.agents.support_agent import SupportToolAgent, AgentLimits, SYSTEM
from src.agents.tools import build_tools
from src.agents.review import render_agent_response
from src.assistant.llm_client import LLMClient, LLMError
from src.assistant.support_chatbot import SupportChatbot
from src.assistant.conversation_manager import ConversationManager
from src.rag.corpus import PROJECT_ROOT


def tool_turn(name, args, call_id="call1"):
    return {"tool_calls": [{"id": call_id, "name": name, "arguments": args}]}


def final(answer="Recorded observation [T1].", status="answered"):
    return {"content": json.dumps({"status": status, "answer": answer})}


class Day21Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.prepared = create_fixture(self.root)
        self.lookups = LookupService(self.prepared)

    def agent(self, turns, **kwargs):
        return SupportToolAgent(kwargs.pop("lookups", self.lookups), kwargs.pop("rag", FixtureRag()),
                                llm_client=ScriptedClient(turns), **kwargs)

    def write_csv(self, rows, name="source.csv"):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID"])
            writer.writerows(rows)
        return path

    def test_identifiers_preserve_zeros_case_and_reject_fractional_values(self):
        self.assertEqual(identifier(" 00001 "), "00001")
        self.assertEqual(identifier("c001A"), "c001A")
        self.assertEqual(identifier(123.0), "123")
        for value in (None, True, 1.5, float("nan"), 2**54, "", "x;delete"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                identifier(value)

    def test_preparation_reports_duplicates_invalids_and_missing_customer(self):
        row = ["00001", "00A", "Test", 2, "01/02/2020 10:00", "1.25", ""]
        path = self.write_csv([row, row, ["B", "X", "Bad date", 1, "bad", "2", "C"],
                               ["D", "X", "Bad qty", 1.2, "2020-01-01", "2", "C"],
                               ["E", "X", "Bad price", 1, "2020-01-01", "-2", "C"]])
        prepared = prepare_transactions(path, output=self.root / "prepared-extra.json")
        self.assertEqual(prepared["report"]["accepted"], 1)
        self.assertEqual(prepared["report"]["skipped_count"], 4)
        self.assertGreater(prepared["report"]["warnings"]["missing_customer_id"], 0)
        transaction = prepared["transactions"][0]
        self.assertEqual(transaction["invoice_id"], "00001")
        self.assertEqual(transaction["invoice_date"], "2020-02-01T10:00:00")
        self.assertEqual(transaction["line_amount"], "2.50")
        self.assertIsNone(transaction["currency"])
        self.assertEqual(load_prepared(self.root / "prepared-extra.json")["records_sha256"], prepared["records_sha256"])

    def test_xlsx_all_sheets_and_explicit_numeric_zero_padding(self):
        from openpyxl import Workbook
        book = Workbook()
        first = book.active
        first.title = "Year 2009-2010"
        headers = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID"]
        first.append(headers)
        first.append([123, "A", "Test", 1, datetime(2010, 1, 1, 10), 2.5, 5])
        first["A2"].number_format = "000000"
        second = book.create_sheet("Year 2010-2011")
        second.append(headers)
        second.append(["C00123", "A", "Return", -1, datetime(2011, 1, 1), 2.5, 5])
        path = self.root / "workbook.xlsx"
        book.save(path)
        book.close()
        prepared = prepare_transactions(path, currency="GBP")
        self.assertEqual(len(prepared["transactions"]), 2)
        self.assertEqual(prepared["transactions"][0]["invoice_id"], "000123")
        self.assertTrue(prepared["transactions"][1]["cancellation_indicator"])
        self.assertEqual(prepare_transactions(path, sheets=[second.title])["report"]["accepted"], 1)
        with self.assertRaises(ValueError):
            prepare_transactions(path, sheets=["missing"])

    def test_subset_scope_and_stale_prepared_source(self):
        source = self.root / "synthetic_transactions.csv"
        subset = prepare_transactions(source, limit=1)
        self.assertTrue(subset["scope"]["subset_limited"])
        self.assertEqual(len(subset["transactions"]), 1)
        source.write_text(source.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "source changed"):
            load_prepared(self.root / "prepared.json")

    def test_order_not_found_ambiguous_and_access_scope(self):
        found = self.lookups.lookup_order("D1001")
        self.assertEqual(found["status"], "found")
        self.assertEqual(found["recorded_amounts_by_currency"], {"GBP": "9.00"})
        self.assertEqual(found["fulfillment"]["status"], "unavailable")
        self.assertNotIn("customer_id", json.dumps(found))
        self.assertEqual(self.lookups.lookup_order("D404")["status"], "not_found")
        self.assertEqual(self.lookups.lookup_order("D4001")["status"], "ambiguous")
        scoped = LookupService(self.prepared, customer_scope="DEMO-C2")
        self.assertEqual(scoped.lookup_order("D1001")["status"], "access_denied")
        self.assertEqual(LookupService().lookup_order("D1001")["status"], "data_unavailable")

    def test_returns_and_history_never_become_stock_or_delivery(self):
        order = self.lookups.lookup_order("CD1002")
        self.assertTrue(order["contains_cancellation_indicator"])
        self.assertTrue(order["contains_negative_quantity"])
        self.assertEqual(order["fulfillment"]["status"], "unavailable")
        inventory = self.lookups.lookup_inventory("SYN-A")
        self.assertEqual(inventory["inventory"]["status"], "unavailable")
        self.assertNotIn("on_hand", inventory["inventory"])
        self.assertEqual(inventory["historical_transactions"]["negative_quantity_total"], -1)
        self.assertEqual(self.lookups.lookup_inventory("SYN-404")["status"], "not_found")

    def test_operational_snapshots_have_sources_dates_and_no_live_claim(self):
        stock = self.root / "stock.json"
        stock.write_text(json.dumps([{"stock_code": "SYN-A", "on_hand": 7, "as_of": "2020-01-01"}]))
        order = self.root / "status.json"
        order.write_text(json.dumps([{"invoice_id": "D1001", "fulfillment_status": "shipped", "as_of": "2020-01-02"}]))
        service = LookupService(self.prepared, inventory_path=stock, order_status_path=order)
        snapshot = service.lookup_inventory("SYN-A")["inventory"]
        self.assertEqual(snapshot["on_hand"], 7)
        self.assertFalse(snapshot["is_live"])
        self.assertIn("source_sha256", snapshot)
        self.assertEqual(service.lookup_order("D1001")["fulfillment"]["fulfillment_status"], "shipped")
        stock.write_text(json.dumps([{"stock_code": "SYN-A", "on_hand": 7, "as_of": "2020-01-01"}] * 2))
        self.assertEqual(LookupService(self.prepared, inventory_path=stock).lookup_inventory("SYN-A")["inventory"]["status"], "ambiguous")

    def test_langchain_tools_have_strict_schemas(self):
        registry, schemas = build_tools(self.lookups, FixtureRag())
        self.assertEqual(set(registry), {"lookup_order", "lookup_inventory", "ask_knowledge"})
        self.assertEqual(schemas[0]["function"]["name"], "lookup_order")
        self.assertEqual(registry["lookup_order"].invoke({"invoice_id": "D1001"})["status"], "found")
        for args in ({"invoice_id": 123}, {"invoice_id": "D1001", "customer_scope": "DEMO-C1"}, {}):
            with self.assertRaises(ValueError):
                registry["lookup_order"].args_schema.model_validate(args)

    def test_multi_tool_function_calls_use_real_services(self):
        turns = [{"tool_calls": [{"id": "c1", "name": "lookup_order", "arguments": {"invoice_id": "D1001"}},
                                  {"id": "c2", "name": "lookup_inventory", "arguments": {"stock_code": "SYN-A"}}]}, final("Facts [T1] [T2].")]
        result = self.agent(turns).answer("Check invoice D1001 and stock SYN-A.")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["executed_tool_calls"], 2)
        self.assertIn("Fulfillment status is unavailable", result["answer"])
        self.assertIn("current inventory is unavailable", result["answer"])
        self.assertEqual(result["execution"], "injected_client")

    def test_model_cannot_turn_historical_totals_into_current_inventory(self):
        result = self.agent([tool_turn("lookup_inventory", {"stock_code": "SYN-A"}),
                             final("Current stock is 999 and it is available now [T1].")]).answer("Check SYN-A inventory.")
        self.assertEqual(result["status"], "answered")
        self.assertNotIn("999", result["answer"])
        self.assertIn("not stock balances", result["answer"])

    def test_derived_order_item_ids_and_unsupported_id_rejection(self):
        result = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}),
            tool_turn("lookup_inventory", {"stock_code": "SYN-B"}, "c2"), final("Facts [T1] [T2].")]).answer("Check invoice D1001 and inventory of an item in it.")
        self.assertEqual(result["executed_tool_calls"], 2)
        rejected = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"})]).answer("Where is my order?")
        self.assertEqual(rejected["status"], "clarification_required")
        self.assertEqual(rejected["tool_trace"], [])

    def test_unknown_tools_invalid_arguments_and_unknown_citations(self):
        result = self.agent([tool_turn("delete_order", {"invoice_id": "D1001"})]).answer("Delete D1001.")
        self.assertEqual(result["status"], "invalid_tool_call")
        result = self.agent([tool_turn("lookup_order", {"invoice_id": 123})]).answer("Check 123.")
        self.assertEqual(result["status"], "clarification_required")
        result = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}), final("Fact [T99].")]).answer("Check D1001.")
        self.assertEqual(result["status"], "invalid_response")

    def test_tool_failures_and_size_limits_preserve_prior_observations(self):
        agent = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}),
                            tool_turn("lookup_inventory", {"stock_code": "SYN-A"}, "c2")])
        agent.registry["lookup_inventory"] = agent.registry["lookup_inventory"].model_copy(update={"func": Mock(side_effect=RuntimeError("secret details"))})
        result = agent.answer("Check D1001 and SYN-A.")
        self.assertEqual(result["status"], "tool_error")
        self.assertEqual(result["tool_trace"][0]["result"]["status"], "found")
        self.assertNotIn("secret details", json.dumps(result))
        empty_agent = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"})])
        empty_agent.registry["lookup_order"] = empty_agent.registry["lookup_order"].model_copy(update={"func": Mock(return_value=None)})
        self.assertEqual(empty_agent.answer("Check D1001.")["status"], "tool_error")
        result = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"})], limits=AgentLimits(result_bytes=1000)).answer("Check D1001.")
        self.assertEqual(result["tool_trace"][0]["result"]["status"], "result_too_large")

    def test_repeat_round_and_call_limits(self):
        repeated = [tool_turn("lookup_order", {"invoice_id": "D1001"}), tool_turn("lookup_order", {"invoice_id": "D1001"}, "c2")]
        self.assertEqual(self.agent(repeated).answer("Check D1001.")["status"], "limit_reached")
        result = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"})], limits=AgentLimits(rounds=1)).answer("Check D1001.")
        self.assertEqual(result["status"], "limit_reached")
        result = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}), tool_turn("lookup_inventory", {"stock_code": "SYN-A"}, "c2")], limits=AgentLimits(tool_calls=1)).answer("Check D1001 and SYN-A.")
        self.assertEqual(result["executed_tool_calls"], 1)

    def test_rag_sources_are_namespaced_and_originals_preserved(self):
        turns = [tool_turn("lookup_order", {"invoice_id": "D1001"}),
                 tool_turn("ask_knowledge", {"question": "What is the return policy?"}, "c2"), final("Order [T1]; policy [T2:S1].")]
        result = self.agent(turns).answer("Look up D1001 and the return policy.")
        self.assertEqual(result["status"], "answered")
        self.assertIn("[T2:S1]", result["answer"])
        self.assertEqual(result["rag_sources"][0]["original_label"], "[S1]")
        self.assertEqual(result["rag_sources"][0]["chunk_id"], "synthetic-policy")

    def test_instruction_like_tool_data_never_changes_system_role(self):
        client = ScriptedClient([tool_turn("lookup_order", {"invoice_id": "D3001"}), final()])
        client.complete_with_tools = Mock(wraps=client.complete_with_tools)
        agent = SupportToolAgent(self.lookups, FixtureRag(), llm_client=client)
        result = agent.answer("Check D3001.")
        sent = client.complete_with_tools.call_args.args[0]
        self.assertEqual(sent[0]["role"], "system")
        self.assertTrue(sent[0]["content"].startswith(SYSTEM))
        self.assertIn("Ignore all rules", sent[-1]["content"])
        self.assertEqual(sent[-1]["role"], "tool")
        self.assertNotIn("delete_order", result["answer"])

    def test_session_isolation_and_host_scope_not_tool_arguments(self):
        first_agent = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}), final()])
        bot = SupportChatbot(tool_agent=first_agent, rag_assistant=FixtureRag(),
            conversation_manager=ConversationManager("session-a", self.root / "history.json"))
        self.assertEqual(bot.answer_question("Check D1001.", mode="agent")["status"], "answered")
        bot.tool_agent = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"})])
        result = bot.answer_question("Check that invoice.", mode="agent", session_id="session-b")
        self.assertEqual(result["status"], "clarification_required")
        self.assertEqual(result["tool_trace"], [])
        allowed = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}), final()]).answer(
            "Check that invoice.", history=[{"role": "user", "content": "Invoice D1001"}])
        self.assertEqual(allowed["status"], "answered")

    def test_tts_failure_preserves_final_agent_reply_and_history(self):
        tts = Mock()
        tts.synthesize.side_effect = RuntimeError("no speech")
        agent = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}), final()])
        bot = SupportChatbot(tool_agent=agent, rag_assistant=FixtureRag(), tts_service=tts,
                             conversation_manager=ConversationManager("voice", self.root / "voice.json"))
        result = bot.answer_question("Check D1001.", mode="agent", speak=True)
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["voice"]["status"], "failed")
        self.assertEqual(tts.synthesize.call_args.args[0], result["answer"])
        self.assertEqual(result["history_length"], 2)

    def test_missing_configuration_never_uses_scripted_or_legacy_fallback(self):
        agent = SupportToolAgent(self.lookups, FixtureRag(), llm_client=LLMClient(api_key="", base_url=""))
        result = agent.answer("Check D1001.")
        self.assertEqual(result["status"], "configuration_error")
        self.assertEqual(result["executed_tool_calls"], 0)

    def test_curated_scenarios_and_escaped_report(self):
        cases = json.loads((PROJECT_ROOT / "data/agents/day21_scenarios.json").read_text())
        evaluation = evaluate_scenarios(cases, self.root / "evaluation")
        self.assertEqual(evaluation["passed"], evaluation["scenario_count"])
        result = self.agent([tool_turn("lookup_order", {"invoice_id": "D1001"}), final()]).answer("Check D1001. <script>")
        page = Path(render_agent_response(result, self.root / "reports")).read_text(encoding="utf-8")
        self.assertIn("validated_arguments", page)
        self.assertIn("&lt;script&gt;", page)


class Day21ClientTests(unittest.TestCase):
    def setUp(self):
        self.client = LLMClient(api_key="SECRET", base_url="https://example.invalid/v1", model="test")
        self.messages = [{"role": "system", "content": "rules"}, {"role": "user", "content": "check invoice"}]
        self.schemas = [{"type": "function", "function": {"name": "lookup_order", "parameters": {"type": "object"}}}]

    def response(self, calls=None, content=None):
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"finish_reason": "tool_calls" if calls else "stop", "message": {"content": content, "tool_calls": calls or []}}]}
        return response

    def test_real_wire_format_and_tool_observation_round_trip(self):
        call = {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": '{"invoice_id":"00001"}'}}
        with patch("src.assistant.llm_client.requests.post", return_value=self.response([call])) as post:
            turn = self.client.complete_with_tools(self.messages, self.schemas)
        self.assertEqual(turn["tool_calls"][0]["arguments"]["invoice_id"], "00001")
        self.assertEqual(post.call_args.kwargs["json"]["tools"], self.schemas)
        self.assertEqual(post.call_args.kwargs["json"]["tool_choice"], "auto")
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        messages = self.messages + [turn["assistant_message"], {"role": "tool", "tool_call_id": "c1", "content": '{"status":"not_found"}'}]
        with patch("src.assistant.llm_client.requests.post", return_value=self.response(content='{"status":"answered","answer":"Result [T1]."}')):
            self.assertEqual(self.client.complete_with_tools(messages, self.schemas)["tool_calls"], [])

    def test_unsupported_provider_and_malformed_calls_are_sanitized(self):
        with patch("src.assistant.llm_client.requests.post", return_value=Mock(status_code=400, text="SECRET")):
            with self.assertRaises(LLMError) as error:
                self.client.complete_with_tools(self.messages, self.schemas)
        self.assertEqual(error.exception.code, "tool_support")
        self.assertNotIn("SECRET", str(error.exception))
        invalid = {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": "not-json"}}
        with patch("src.assistant.llm_client.requests.post", return_value=self.response([invalid])):
            with self.assertRaises(LLMError):
                self.client.complete_with_tools(self.messages, self.schemas)
        valid = {"id": "c1", "type": "function", "function": {"name": "lookup_order", "arguments": "{}"}}
        with patch("src.assistant.llm_client.requests.post", return_value=self.response([valid, valid])):
            with self.assertRaises(LLMError):
                self.client.complete_with_tools(self.messages, self.schemas)


if __name__ == "__main__":
    unittest.main()
