"""Stream crossfade frames to a real MP4 using the existing OpenCV dependency."""
from pathlib import Path

from PIL import Image

from .variations import integer, load_image, number


def create_promo_video(images, output_path, *, duration=6.0, fps=12, width=512, height=512):
    import cv2
    import numpy as np

    images = list(images)
    if not 2 <= len(images) <= 16:
        raise ValueError("Choose between 2 and 16 ordered images for the promo clip.")
    number(duration, "duration", 1, 30)
    integer(fps, "fps", 1, 30)
    if round(duration * fps) < len(images):
        raise ValueError("Increase duration or fps to show every selected image.")
    for value, name in ((width, "width"), (height, "height")):
        integer(value, name, 64, 1024)
        if value % 2:
            raise ValueError("Video dimensions must be even.")
    frames = [cv2.cvtColor(np.array(load_image(path, (width, height))), cv2.COLOR_RGB2BGR) for path in images]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.stem + ".partial.mp4")
    count = round(duration * fps)
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV cannot open the mp4v encoder. Install an OpenCV build with MP4 support.")
        for index in range(count):
            position = index / (count - 1) * (len(frames) - 1)
            left = min(int(position), len(frames) - 2)
            alpha = position - left
            writer.write(cv2.addWeighted(frames[left], 1 - alpha, frames[left + 1], alpha, 0))
        writer.release()
        capture = cv2.VideoCapture(str(temporary))
        try:
            if not capture.isOpened() or int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) != count or not capture.read()[0]:
                raise RuntimeError("Exported MP4 could not be decoded; check OpenCV codec support.")
        finally:
            capture.release()
        temporary.replace(output_path)
    finally:
        writer.release()
        temporary.unlink(missing_ok=True)
    return {"file": output_path.name, "method": "crossfade interpolation (not model-generated motion)",
            "codec": "mp4v", "fps": fps, "frame_count": count, "duration": count / fps,
            "width": width, "height": height}


def create_preview(images, output_path, *, duration=6.0):
    """Small animated GIF guarantees a browser preview without an MP4 codec."""
    frames = [load_image(path, (256, 256)) for path in images]
    count = max(len(frames), round(duration * 6))
    preview = []
    for index in range(count):
        position = index / (count - 1) * (len(frames) - 1)
        left = min(int(position), len(frames) - 2)
        preview.append(Image.blend(frames[left], frames[left + 1], position - left).convert("P", palette=Image.Palette.ADAPTIVE))
    preview[0].save(output_path, save_all=True, append_images=preview[1:],
                    duration=round(duration * 1000 / count / 10) * 10, loop=0, optimize=False)
