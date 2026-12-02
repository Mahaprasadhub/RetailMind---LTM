"""Explicit scripted routing/function calls, real LangGraph and fixture lookup services."""
import copy
import json
from pathlib import Path

from .scenarios import ScriptedClient, FixtureRag, create_fixture
from .lookups import LookupService
from .orchestrator import SupportWorkflow
from .workflow_state import WorkflowLimits


class SupervisorScript:
    def __init__(self, decisions):
        self.decisions = iter(copy.deepcopy(decisions))
        self.messages = []

    def is_configured(self):
        return True

    def generate_messages(self, messages, **kwargs):
        self.messages.append(copy.deepcopy(messages))
        return json.dumps(next(self.decisions))


def tool_turns(name, arguments):
    calls = [{'id': f'call-{i}', 'name': name, 'arguments': item} for i, item in enumerate(arguments)]
    label = '[T1:S1]' if name == 'ask_knowledge' else '[T1]'
    return [{'tool_calls': calls}, {'content': json.dumps({'status': 'answered', 'answer': 'Inspect evidence ' + label})}]


def run_case(case, prepared):
    scripts = {role: iter(copy.deepcopy(visits)) for role, visits in case.get('specialists', {}).items()}
    flow = SupportWorkflow(LookupService(None if case.get('no_data') else prepared, customer_scope=case.get('customer_scope'),
                                       max_lines=case.get('max_lines', 20)), FixtureRag(),
        llm_client=SupervisorScript(case['supervisor']), limits=WorkflowLimits(**case.get('limits', {})),
        specialist_client_factory=lambda role: ScriptedClient(next(scripts[role])),
        execution_label='scripted_supervisor_and_function_calls_real_graph_fixture_services')
    return flow.answer(case['question'], history=case.get('history'), session_id=case.get('session', 'scenario'))


def evaluate(cases, output_dir):
    if not isinstance(cases, list) or not 1 <= len(cases) <= 40:
        raise ValueError('Use 1–40 transparent scripted scenarios.')
    prepared = create_fixture(Path(output_dir) / 'fixtures')
    rows = []
    for case in cases:
        result = run_case(case, prepared)
        checks = {'status': result['status'] == case['expected_status'],
                  'specialists': [e['node'] for e in result['events'] if e['node'] != 'supervisor'] == case['expected_specialists'],
                  'tools': [e['tool'] for e in result['tool_trace']] == case['expected_tools'],
                  'observation_statuses': [e['result']['status'] for e in result['tool_trace']] == case['expected_observation_statuses'],
                  'validated_arguments': [e['arguments'] for e in result['tool_trace']] == case['expected_arguments'],
                  'evidence_references': len(result['citations']) >= case.get('minimum_references', 0),
                  'pending': result['pending_tasks'] == case.get('expected_pending', [])}
        rows.append({'id': case['id'], 'checks': checks, 'passed': all(checks.values()), 'result': result})
    return {'execution': 'scripted_route_conformance_not_live_accuracy', 'scenario_count': len(rows),
            'passed': sum(row['passed'] for row in rows), 'scenarios': rows,
            'notice': 'Real LangGraph, LangChain tools and synthetic lookup services; mocked routing, function calls and policy generation. Not factual-answer accuracy.'}
