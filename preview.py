"""Display an image beside its normalized YOLO detection labels."""

from PIL import Image, ImageDraw, ImageFont, ImageOps


def render(image, filename, names, boxes):
    ink, accent, paper = "#10283c", "#107765", "#f5f7fa"
    report = Image.new("RGB", (1280, 728), paper)
    draw = ImageDraw.Draw(report)
    small = ImageFont.load_default(size=21)
    medium = ImageFont.load_default(size=26)
    title = ImageFont.load_default(size=36)

    def text(point, value, font=small, color=ink, limit=390):
        if font.getlength(value) > limit:
            value = value[:50]
            while font.getlength(value + "...") > limit:
                value = value[:-1]
            value += "..."
        draw.text(point, value, font=font, fill=color, anchor="lm")

    draw.rectangle((0, 0, 1279, 95), fill=ink)
    text((40, 46), "YOLO  /  Label preview", title, "white", 680)
    text((850, 46), filename, medium, "#a6e6d8")

    frame = ImageOps.contain(image, (768, 576))
    left, top = 40 + (768 - frame.width) // 2, 124 + (576 - frame.height) // 2
    report.paste(frame, (left, top))
    for category, x, y, w, h in boxes:
        cx, cy = left + x * frame.width, top + y * frame.height
        dx, dy = w * frame.width / 2, h * frame.height / 2
        edge = (cx - dx, cy - dy, cx + dx, cy + dy)
        draw.rectangle(edge, outline=ink, width=5)
        draw.rectangle(edge, outline="white", width=2)
        for width, color in ((7, ink), (3, "white")):
            draw.line((cx - 11, cy, cx + 11, cy), fill=color, width=width)
            draw.line((cx, cy - 11, cx, cy + 11), fill=color, width=width)
        label = f"ID {category}"
        badge = medium.getlength(label) + 22
        bx, by = min(cx - dx, 808 - badge), max(106, cy - dy - 40)
        draw.rectangle((bx, by, bx + badge, by + 40), fill=ink)
        text((bx + 11, by + 19), label, medium, "white")

    text((850, 146), "Normalized coordinates", medium)
    text((850, 189), "Origin at top left", small, accent)
    for index, (category, x, y, w, h) in enumerate(boxes[:3]):
        y0 = 230 + index * 143
        draw.line((850, y0, 1240, y0), fill="#c5cfd6", width=2)
        text((850, y0 + 31), f"ID {category}    {names[category]}", medium, accent)
        text((850, y0 + 74), "Center (x, y)")
        text((1030, y0 + 74), f"{x:.4f},  {y:.4f}")
        text((850, y0 + 108), "Size (w, h)")
        text((1030, y0 + 108), f"{w:.4f},  {h:.4f}")
    if not boxes:
        text((850, 267), "Background only", medium)
    count = f"First 3 of {len(boxes)} boxes" if len(boxes) > 3 else f"{len(boxes)} labeled boxes"
    text((850, 683), f"{image.width} x {image.height} px    /    {count}")
    return report
