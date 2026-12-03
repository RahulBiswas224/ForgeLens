"""Pull basic facts and EXIF details out of an uploaded image."""
from PIL import ExifTags, Image
import io

_WANTED = ("Make", "Model", "Software", "DateTime")


def read_metadata(data, filename="image", size_bytes=None):
    """data: the raw bytes of the file. Returns an ordered dict of readable values."""
    info = {"File": filename}
    img = Image.open(io.BytesIO(data))
    info["Format"] = img.format or "unknown"
    info["Dimensions"] = f"{img.width} x {img.height}"
    size = size_bytes if size_bytes is not None else len(data)
    info["File size"] = f"{size / 1024:.0f} KB"
    info["Colour mode"] = img.mode

    exif = {}
    try:
        raw = img.getexif()
        for tag_id, value in raw.items():
            exif[ExifTags.TAGS.get(tag_id, tag_id)] = value
    except Exception:
        pass

    info["Camera"] = " ".join(str(exif[k]).strip() for k in ("Make", "Model") if k in exif) \
        or "Not found in EXIF"
    info["Software"] = str(exif["Software"]).strip() if "Software" in exif else "Not found in EXIF"
    info["Last modified"] = str(exif["DateTime"]) if "DateTime" in exif else "Not found in EXIF"
    return info
