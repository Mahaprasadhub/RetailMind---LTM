"""Offline review, ordered selection persistence, and portable campaign ZIPs."""
from __future__ import annotations

import base64
import html
import json
import shutil
from pathlib import Path
from uuid import uuid4
from zipfile import ZipFile, ZIP_DEFLATED

from .promo_video import create_preview, create_promo_video
from .variations import write_json


def asset_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or invalid run asset: {relative}")
    return path


def read_manifest(root):
    root = Path(root)
    payload = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if payload.get("status") != "complete":
        raise ValueError("Only a successfully completed variation run can be curated.")
    return payload


def save_selection(run_dir, variation_ids):
    root = Path(run_dir)
    manifest = read_manifest(root)
    ids = list(variation_ids)
    valid = {item["id"] for item in manifest["variations"]}
    if not ids or any(not isinstance(item, str) for item in ids) or len(ids) != len(set(ids)) or any(item not in valid for item in ids):
        raise ValueError("Select unique variation IDs belonging to this run, in playback order.")
    payload = {"run_id": manifest["run_id"], "selected_ids": ids}
    write_json(root / "selection.json", payload)
    write_review(root)
    return payload


def write_review(run_dir):
    root = Path(run_dir)
    manifest = read_manifest(root)
    selected = []
    if (root / "selection.json").exists():
        selected = json.loads((root / "selection.json").read_text(encoding="utf-8"))["selected_ids"]

    def image_tag(relative):
        data = base64.b64encode(asset_path(root, relative).read_bytes()).decode("ascii")
        return f'<img src="data:image/png;base64,{data}" alt="Product comparison image">'

    cards = [f'<article><h2>Catalog original (prepared)</h2>{image_tag("source.png")}</article>']
    for record in manifest["variations"]:
        key = html.escape(record["id"], quote=True)
        checked = "checked" if record["id"] in selected else ""
        cards.append(f'<article><h2>{key}</h2>{image_tag(record["image"])}'
                     f'<p>Strength {record["strength"]} · Guidance {record["guidance_scale"]} · Seed {record["seed"]}</p>'
                     f'<p>{html.escape(record["prompt"])}</p>'
                     f'<label><input type="checkbox" value="{key}" {checked}> Select {key}</label>'
                     f'<p><a href="{html.escape(record["image"], quote=True)}" download>Download image</a></p></article>')
    video = ""
    if (root / "latest_campaign.json").exists():
        latest = json.loads((root / "latest_campaign.json").read_text(encoding="utf-8"))
        folder = html.escape(latest["folder"], quote=True)
        video = (f'<h2>Latest campaign</h2><img style="width:256px" src="{folder}/preview.gif" alt="Animated crossfade preview">'
                 f'<video controls src="{folder}/promo.mp4"></video>'
                 '<p>Animated GIF preview shown above. Crossfade clip; browser MP4 codec support varies.</p>'
                 f'<a href="{folder}/promo.mp4" download>Download MP4</a> · '
                 f'<a href="{folder}.zip" download>Download campaign ZIP</a>')
    page = '''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RetailMind creative review</title>
<style>body{font:16px system-ui;margin:32px;background:#f5f7fb;color:#17233b}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:20px}article{background:white;padding:18px;border-radius:12px}img{width:100%;max-height:360px;object-fit:contain}video{width:min(100%,640px)}button,input{padding:10px}#order{width:min(90%,500px)}a{color:#174cad}</style>
<h1>RetailMind · Day 16 creative review</h1>
<p>Lower strength generally preserves more of the original; higher strength permits more reinterpretation.</p>
<p>Review product identity, logos, colors and factual details before campaign use.</p>
<p>Select images, then edit the comma-separated IDs below to set playback order.</p>
<label>Playback order <input id="order" aria-label="Playback order"></label>
<button id="save">Download selection.json</button><p id="message" role="status"></p>
<p>Apply the downloaded selection with the curate command in the Day 16 walkthrough. Selection is persisted to the run when that command succeeds.</p><main>'''
    # Escape '<' in JSON embedded into scripts, even for externally edited manifests.
    js_run = json.dumps(manifest["run_id"]).replace("<", "\\u003c")
    js_selected = json.dumps(selected).replace("<", "\\u003c")
    page += "".join(cards) + "</main>" + video + '''<script>
const runId=RUN_ID;const order=document.getElementById('order');order.value=SELECTED.join(',');
const boxes=[...document.querySelectorAll('input[type=checkbox]')];
boxes.forEach(box=>box.addEventListener('change',()=>{let ids=order.value.split(',').map(x=>x.trim()).filter(Boolean);ids=ids.filter(x=>x!==box.value);if(box.checked)ids.push(box.value);order.value=ids.join(',');}));
document.getElementById('save').onclick=()=>{const ids=order.value.split(',').map(x=>x.trim()).filter(Boolean);const valid=boxes.map(x=>x.value);if(!ids.length||new Set(ids).size!==ids.length||ids.some(x=>!valid.includes(x))){document.getElementById('message').textContent='Choose unique valid IDs.';return;}const blob=new Blob([JSON.stringify({run_id:runId,selected_ids:ids},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='selection.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
</script></html>'''.replace("RUN_ID", js_run).replace("SELECTED", js_selected)
    (root / "review.html").write_text(page, encoding="utf-8")
    return root / "review.html"


def curate_campaign(run_dir, variation_ids=None, *, selection_file=None, duration=6.0, fps=12):
    root = Path(run_dir).resolve()
    manifest = read_manifest(root)
    if selection_file is not None:
        if variation_ids is not None:
            raise ValueError("Provide IDs or a selection file, not both.")
        selection = json.loads(Path(selection_file).read_text(encoding="utf-8"))
        if selection.get("run_id") != manifest["run_id"]:
            raise ValueError("Selection file belongs to another run.")
        variation_ids = selection["selected_ids"]
    if variation_ids is None:
        selection = json.loads((root / "selection.json").read_text(encoding="utf-8"))
        variation_ids = selection["selected_ids"]
    ids = list(variation_ids)
    records = {item["id"]: item for item in manifest["variations"]}
    if not 2 <= len(ids) <= 16 or any(not isinstance(key, str) for key in ids) or len(set(ids)) != len(ids) or any(key not in records for key in ids):
        raise ValueError("Choose 2–16 unique variation IDs from this run, in playback order.")
    chosen = [records[key] for key in ids]
    paths = [asset_path(root, item["image"]) for item in chosen]
    folder = f"campaigns/{uuid4().hex}"
    target = root / folder
    target.mkdir(parents=True)
    try:
        video = create_promo_video(paths, target / "promo.mp4", duration=duration, fps=fps,
                                   width=chosen[0]["width"], height=chosen[0]["height"])
        create_preview(paths, target / "preview.gif", duration=video["duration"])
        video["preview"] = {"file": "preview.gif", "format": "animated GIF", "width": 256, "height": 256,
                            "note": "Low-resolution preview; timing rounded to GIF centiseconds."}
        for record, path in zip(chosen, paths):
            shutil.copy2(path, target / f"{record['id']}.png")
        shutil.copy2(asset_path(root, "source.png"), target / "source.png")
        campaign = {**manifest, "selected_ids": ids,
                    "variations": [{**item, "image": f"{item['id']}.png"} for item in chosen],
                    "video": {**video, "selected_ids": ids}}
        write_json(target / "manifest.json", campaign)
        with ZipFile(target.with_suffix(".zip"), "w", ZIP_DEFLATED) as bundle:
            for path in sorted(target.iterdir()):
                bundle.write(path, path.name)
    except Exception:
        # Keep a failed export out of the visible campaign list; retain diagnostics on disk.
        raise
    save_selection(root, ids)
    write_json(root / "latest_campaign.json", {"folder": folder})
    write_review(root)
    return {"campaign_dir": str(target), "zip_path": str(target.with_suffix('.zip')), "video": video}
