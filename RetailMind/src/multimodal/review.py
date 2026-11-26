"""Portable local result pages with embedded thumbnails and WAV playback."""
import base64
import html
import io
import shutil
from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageOps

from .catalog import DEFAULT_OUTPUT, write_json


def render_response(response, output_dir=None):
    root = Path(output_dir or DEFAULT_OUTPUT / "reports").resolve() / uuid4().hex
    root.mkdir(parents=True)
    write_json(root / "response.json", response)
    escape = lambda value: html.escape(str(value), quote=True)
    audio = ""
    voice = response.get("voice", {})
    if voice.get("status") == "ready":
        shutil.copy2(voice["audio_path"], root / "reply.wav")
        encoded_audio = base64.b64encode((root / "reply.wav").read_bytes()).decode("ascii")
        audio = (f'<h2>Voice reply</h2><audio controls preload="metadata" src="data:audio/wav;base64,{encoded_audio}" '
                 'aria-label="Spoken assistant reply"></audio><p><a href="reply.wav" download>Download WAV</a></p>')
    elif voice.get("status") == "failed":
        audio = f'<p role="status">Voice unavailable: {escape(voice["error"])}</p>'
    cards = []
    for product in response.get("products", []):
        with Image.open(product["image_path"]) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            image.thumbnail((280, 280))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        cards.append(f'<article><h2>{product["rank"]}. {escape(product["name"])}</h2>'
                     f'<img alt="{escape(product["name"])}" src="data:image/png;base64,{encoded}">'
                     f'<p>{escape(product["product_id"])}</p><p>{escape(product["description"])}</p>'
                     f'<p>Similarity: {product["similarity"]:.4f}</p></article>')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RetailMind voice and search</title>
<style>body{font:16px system-ui;margin:32px;color:#17233b;background:#f5f7fb}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:20px}article{padding:20px;border-radius:12px;background:white}img{width:100%;max-height:280px;object-fit:contain}a{color:#174cad}.answer{white-space:pre-wrap}</style>
<h1>RetailMind · Voice and product search</h1>'''
    page += (f'<p>Request: {escape(response["question"])}</p><p class="answer">{escape(response["answer"])}</p>'
             + audio + f'<p>{escape(response.get("score_notice", ""))}</p><main>' + "".join(cards)
             + '</main><p>Run another support or search command to create a new result page.</p><a href="response.json" download>Download result JSON</a></html>')
    (root / "review.html").write_text(page, encoding="utf-8")
    return str(root / "review.html")
