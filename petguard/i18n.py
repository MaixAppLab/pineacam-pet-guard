"""Shared device and web translations."""
import html
import json
import re

from . import paths


def load_language(root):
    directory = root/'config'
    try:
        language = json.loads((directory/'policy.json').read_text(encoding='utf-8')).get('language')
    except (OSError,ValueError,AttributeError):
        language = None
    language = 'en' if language == 'en' else 'zh'
    path = directory/'i18n.json'
    if not path.is_file():
        path = paths.DATA/'dashboard/i18n.json'
    catalog = json.loads(path.read_text(encoding='utf-8'))
    selected = catalog.get(language, {})
    return language, {key: selected.get(key) or default for key, default in catalog['zh'].items()}


LANGUAGE, STRINGS = load_language(paths.ROOT)


def tr(key, **values):
    return STRINGS[key].format(**values)


def localized_page(source):
    strings = json.dumps(STRINGS,ensure_ascii=False).replace('<', r'\u003c')
    page = re.sub(r'{{(\w+)}}',lambda m: html.escape(tr(m[1])),source)
    return page.replace('@@LANG@@', LANGUAGE).replace('@@STRINGS@@',strings).encode('utf-8')
