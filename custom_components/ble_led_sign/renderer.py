import os
import re

from homeassistant.components.recorder.history import get_significant_states
from homeassistant.exceptions import HomeAssistantError
from imagespec import RenderContext, RenderError, render

from .drivers.coolled.colors import get_palette


def map_weather_icon(icon: str) -> str:
    if icon.startswith("weather-"):
        weather_mapping = {
            "clear-night": "night",
            "partlycloudy": "partly-cloudy",
            "exceptional": "sunny-off",
        }
        clean_icon = icon.removeprefix("weather-")
        mapped = weather_mapping.get(clean_icon, clean_icon)
        return f"weather-{mapped}"
    else:
        return icon


def _make_context(hass, *, default_font, palette):
    def font_resolver(name):
        base_name = os.path.basename(name)

        # 1. Check local components fonts/ directory
        local_font_dir = os.path.join(os.path.dirname(__file__), "fonts")
        local_path = os.path.join(local_font_dir, base_name)
        if os.path.exists(local_path):
            return local_path

        # Also check inside fonts/galmuri/
        galmuri_path = os.path.join(local_font_dir, "galmuri", base_name)
        if os.path.exists(galmuri_path):
            return galmuri_path

        # 2. Check Home Assistant www/fonts
        www_fonts_dir = hass.config.path("www/fonts")
        www_path = os.path.join(www_fonts_dir, base_name)
        if os.path.exists(www_path):
            return www_path

        # 3. Check system font directories (Windows, Linux, macOS)
        system_font_dirs = [
            r"C:\Windows\Fonts",  # Windows
            "/usr/share/fonts",   # Linux
            "/usr/local/share/fonts",
            "/System/Library/Fonts",  # macOS
            "/Library/Fonts",
            os.path.expanduser("~/Library/Fonts"),
        ]
        for font_dir in system_font_dirs:
            if os.path.isdir(font_dir):
                sys_path = os.path.join(font_dir, base_name)
                if os.path.exists(sys_path):
                    return sys_path
                # Case-insensitive search for Windows
                if os.name == "nt":
                    for fname in os.listdir(font_dir):
                        if fname.lower() == base_name.lower():
                            return os.path.join(font_dir, fname)

        return None

    def history_provider(entity_ids, start, end):
        return get_significant_states(
            hass,
            start_time=start,
            entity_ids=list(entity_ids),
            significant_changes_only=False,
            minimal_response=True,
            no_attributes=False,
        )

    return RenderContext(
        font_resolver=font_resolver,
        history_provider=history_provider,
        default_font=default_font,
        palette=palette,
    )


_HAS_CYRILLIC = re.compile(r"[\u0400-\u04FF]")  # Cyrillic Unicode block


def _choose_font(payload) -> str:
    """Return font name: Galmuri14.ttf for Latin, system font with Cyrillic support if needed."""
    if not isinstance(payload, list):
        return "Galmuri14.ttf"
    for element in payload:
        if isinstance(element, dict) and element.get("type") == "text":
            value = str(element.get("value", ""))
            if _HAS_CYRILLIC.search(value):
                # Use system font that supports Cyrillic (Arial, DejaVu Sans, etc.)
                return "Arial"
    return "Galmuri14.ttf"


def render_image(entity_id, device, service, hass):
    color_type = device.color_type

    # Deduplicate palette colors while preserving order
    palette = []
    for val in get_palette(color_type).values():
        if val not in palette:
            palette.append(val)

    bg_name = service.data.get("background", "black")
    payload = service.data.get("payload", "")

    # Preprocess icon values to support weather icon mapping
    # Also auto-center text vertically if y not specified
    if isinstance(payload, list):
        for element in payload:
            if (
                isinstance(element, dict)
                and element.get("type") == "icon"
                and "value" in element
            ):
                element["value"] = map_weather_icon(str(element["value"]))
            # Auto-center text vertically if y not specified
            if isinstance(element, dict) and element.get("type") == "text":
                if "y" not in element and "y_start" not in element:
                    # Use font size to estimate text height, center in matrix
                    size = element.get("size", 14)
                    element["y"] = max(0, (device.height - size) // 2)

    # Choose font based on text content (Cyrillic -> system font)
    font_name = _choose_font(payload)

    try:
        return render(
            payload=payload,
            width=device.width,
            height=device.height,
            rotate=int(service.data.get("rotate", 0)),
            rotate_mode="canvas",  # fixed resolution LED sign panel
            background=bg_name,
            context=_make_context(hass, default_font=font_name, palette=palette),
        )
    except RenderError as err:
        raise HomeAssistantError(str(err)) from err
