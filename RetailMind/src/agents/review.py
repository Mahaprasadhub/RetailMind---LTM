"""Agent evidence reports extend the existing local HTML/WAV renderer."""
import html
import json
from pathlib import Path

from src.multimodal.review import render_response


def render_agent_response(result, output_dir):
    path = Path(render_response(result, output_dir))
    page = path.read_text(encoding="utf-8")
    sections = ['<h2>Read-only tool execution trace</h2><p>Local staff/demo workflow. Tool references identify observations; policy source references do not prove semantic entailment.</p>']
    if result.get('mode') == 'orchestration':
        summary = {key: result.get(key) for key in
            ('execution', 'status', 'plan', 'events', 'pending_tasks', 'identifiers', 'usage', 'limits', 'permissions')}
        summary['outcomes'] = {key: {'specialist': value['agent'], 'status': value['status'],
            'agent_status': value['result']['status'], 'error_code': value['result'].get('error_code')}
            for key, value in result.get('outcomes', {}).items()}
        sections.insert(0, '<h2>LangGraph handoffs and completion</h2><p>' +
            html.escape(' → '.join(result.get('node_sequence', []))) +
            '</p><details open><summary>Routes, specialist outcomes and execution limits</summary><pre style="white-space:pre-wrap">' +
            html.escape(json.dumps(summary, indent=2)) + '</pre></details>')
    for entry in result.get("tool_trace", []):
        sections.append('<article><h3>' + html.escape(entry["label"] + " " + entry["tool"]) + '</h3><pre style="white-space:pre-wrap">' +
                        html.escape(json.dumps({"validated_arguments": entry["arguments"], "result": entry["result"]}, indent=2)) + '</pre></article>')
    for source in result.get("rag_sources", []):
        sections.append('<article><h3>' + html.escape(source["label"]) + '</h3><pre style="white-space:pre-wrap">' + html.escape(json.dumps(source, indent=2)) + '</pre></article>')
    page = page.replace('</html>', ''.join(sections) + '</html>').replace('RetailMind voice and search', 'RetailMind read-only support agent').replace('Voice and product search', 'Read-only support agent')
    page = page.replace('<main>', '<p>Execution: ' + html.escape(result.get('execution', 'existing_rag_pipeline')) + '</p><main>', 1)
    if result.get('mode') == 'orchestration':
        page = page.replace('RetailMind read-only support agent', 'RetailMind multi-agent workflow').replace('Read-only support agent', 'Multi-agent support workflow')
    path.write_text(page, encoding="utf-8")
    return str(path)
