"""Pin the renderer's "sans" family to Noto Sans (else host-dependent). Import before rendering."""
from string import Template

from font_configurator import fontconfig_managers as _fm

_ALIAS = "    <alias><family>sans</family><prefer><family>Noto Sans</family></prefer></alias>\n"

for _name in ("DARWIN_FONTCONFIG_TEMPLATE_CONFIG_MINIMAL", "LINUX_FONTCONFIG_TEMPLATE_CONFIG_MINIMAL"):
    _template = getattr(_fm, _name).template
    if "<alias>" not in _template:
        setattr(_fm, _name, Template(_template.replace("</fontconfig>", _ALIAS + "</fontconfig>")))
