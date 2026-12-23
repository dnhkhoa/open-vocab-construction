"""Compose annotated JPEG previews at display size, keeping exported masks native."""
from io import BytesIO

from PIL import Image, ImageDraw


PREVIEW_LIMIT = (840, 840)


def render_preview(image, detections, masks):
    native_w, native_h = image.size
    frame = image.copy()
    frame.thumbnail(PREVIEW_LIMIT)
    width, height = frame.size
    scale_x, scale_y = width / native_w, height / native_h

    if masks:
        import numpy as np
        from pycocotools.mask import decode

        needs_resize = frame.size != image.size
        if needs_resize:
            yy = np.minimum(((np.arange(height)+.5)/scale_y).astype(np.intp), native_h-1)
            xx = np.minimum(((np.arange(width)+.5)/scale_x).astype(np.intp), native_w-1)
        for mask in masks:
            rle = mask.segmentation
            native = decode({"size": rle["size"], "counts": rle["counts"].encode("ascii")})
            bitmap = native[yy[:, None], xx] if needs_resize else native
            alpha = Image.fromarray(bitmap * 105)
            frame.paste((25, 180, 240), (0, 0, width, height), alpha)

    draw = ImageDraw.Draw(frame)
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox_xyxy
        box = (x1*scale_x, y1*scale_y, x2*scale_x, y2*scale_y)
        color = "#ffdb73" if detection.label.startswith("no_") else "#75ecfa"
        draw.rectangle(box, outline=color, width=2)
        text = f"{detection.label} {detection.confidence:.2f}"
        end = draw.textlength(text)
        left, top = max(0, min(box[0], width-end-6)), max(0, box[1]-15)
        draw.rectangle((left, top, min(width, left+end+5), top+15), fill="#142921")
        draw.text((left+2, top), text, fill=color)
    preview = BytesIO()
    frame.save(preview, format="JPEG", quality=89)
    return preview.getvalue()
