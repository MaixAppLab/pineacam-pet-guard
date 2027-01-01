import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from petguard import config, i18n, paths, profiles, traits, ui, vision


class LanguageTests(unittest.TestCase):
    def test_bilingual_traits_through_save_and_reload(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, 'DATA', Path(tmp)), \
                patch.object(profiles, 'PROFILE_REV', 0):
            for species, chinese in [('cat', '猫'), ('dog', '狗')]:
                for size, translated in [('small', '小型'), ('medium', '中型'), ('large', '大型')]:
                    for raw_species in (species, chinese):
                        for raw_size in (size, translated):
                            with self.subTest(species=raw_species, size=raw_size):
                                pet = dict(name='测试', species=raw_species, size=raw_size,
                                           colors=['白色'], description='白色短毛', allowed=True)
                                profiles.save_managed_profiles([pet])
                                (prompt, names), *_ = config.identity_config()
                                self.assertEqual(names, {'测试': species})
                                self.assertIn(raw_species, prompt)
                                self.assertIn(raw_size, prompt)
                                web = profiles.web_profiles(paths.ROOT)[0][0]
                                self.assertEqual((web['species'], web['size']), (species, size))
                                self.assertEqual(ui.PetSettings(paths.ROOT).pet, web)
                                profiles.save_managed_profiles(profiles.validate_profiles([pet], paths.ROOT))
                                self.assertEqual(config.identity_config()[0][1], names)
                                for reply in (species, chinese):
                                    result = vision.parse_pet(dict(name='测试', species=reply, confidence=.9), names)
                                    self.assertEqual(result[0], '测试')

    def test_chinese_traits_and_model_reply(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(paths, 'DATA', Path(tmp)):
            pet = dict(name='小花', species='猫', size='小型', colors=['白色'], description='白猫', allowed=True)
            (Path(tmp)/'profiles.json').write_text(json.dumps({'pets':[pet]}))
            (prompt, names), *_ = config.identity_config()
            self.assertIn('小型',prompt)
            self.assertEqual(names, {'小花':'cat'})
            self.assertEqual(profiles.web_profiles(paths.ROOT)[0][0]['species'], 'cat')
            self.assertEqual(ui.PetSettings(paths.ROOT).pet['size'], 'small')
            for species in ('猫','cat'):
                self.assertEqual(vision.parse_pet(dict(name='小花',species=species,confidence=.9),names)[0],'小花')
            with self.assertRaises(ValueError):
                vision.parse_pet(dict(name='小花',species='狗',confidence=.9),names)
            self.assertEqual([traits.size_id(v) for v in ('小型','中型','大型')], ['small','medium','large'])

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
