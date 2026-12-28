import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from petguard import i18n, profiles, ui


class LanguageTests(unittest.TestCase):
    def test_catalog_and_rendered_pages(self):
        root = Path(__file__).resolve().parents[1]
        source = (root/'web/index.html').read_text()
        catalog = json.loads((root/'config/i18n.json').read_text())
        self.assertEqual(set(catalog), {'zh','en'})
        self.assertEqual(catalog['zh'].keys(), catalog['en'].keys())
        for key, zh in catalog['zh'].items():
            en = catalog['en'][key]
            self.assertTrue(zh and en, key)
            self.assertEqual(sorted(re.findall(r'{\w+}', zh)),
                             sorted(re.findall(r'{\w+}', en)), key)
        for key in re.findall(r"\bt\('([A-Za-z_]+)'", source):
            self.assertIn(key,catalog['zh'])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp)/'config'; cfg.mkdir()
            (cfg/'i18n.json').write_text(json.dumps(catalog))
            for value, expected in [(None,'zh'),('fr','zh'),('en','en'),('zh','zh')]:
                (cfg/'policy.json').write_text(json.dumps({'language':value}))
                lang,strings = i18n.load_language(Path(tmp))
                self.assertEqual(lang,expected)
                self.assertEqual(strings,catalog[expected])
                with patch.multiple(i18n, LANGUAGE=lang, STRINGS=strings):
                    page = i18n.localized_page(source).decode()
                    self.assertIn(f'lang="{expected}"',page)
                    self.assertIn(f'<h1>{strings["statistics"]}</h1>',page)
                    self.assertNotIn('Changes are saved on this camera.',page)
                    self.assertNotIn('@@STRINGS@@',page)
                    self.assertNotRegex(page,r'{{\w+}}')
                    self.assertEqual(ui.device_controls(True,False,False,False,False,True)[1][0],strings['start'])
                    with self.assertRaisesRegex(profiles.ProfileError,strings['badCount']):
                        profiles.validate_profiles([],root)
