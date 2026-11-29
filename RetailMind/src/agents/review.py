"""Agent evidence reports extend the existing local HTML/WAV renderer."""
import html
import json
from pathlib import Path

from src.multimodal.review import render_response


def render_agent_response(result, output_dir):
    path = Path(render_response(result, output_dir))
    page = path.read_text(encoding="utf-8")
    sections = ['<h2>Read-only tool execution trace</h2><p>Local staff/demo workflow. Tool references identify observations; policy source references do not prove semantic entailment.</p>']
    for entry in result.get("tool_trace", []):
        sections.append('<article><h3>' + html.escape(entry["label"] + " " + entry["tool"]) + '</h3><pre style="white-space:pre-wrap">' +
                        html.escape(json.dumps({"validated_arguments": entry["arguments"], "result": entry["result"]}, indent=2)) + '</pre></article>')
    for source in result.get("rag_sources", []):
        sections.append('<article><h3>' + html.escape(source["label"]) + '</h3><pre style="white-space:pre-wrap">' + html.escape(json.dumps(source, indent=2)) + '</pre></article>')
    page = page.replace('</html>', ''.join(sections) + '</html>').replace('RetailMind voice and search', 'RetailMind read-only support agent').replace('Voice and product search', 'Read-only support agent')
    page = page.replace('<main>', '<p>Execution: ' + html.escape(result.get('execution', 'existing_rag_pipeline')) + '</p><main>', 1)
    path.write_text(page, encoding="utf-8")
    return str(path)
