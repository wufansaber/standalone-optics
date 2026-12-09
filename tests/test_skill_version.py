"""The CLI and installed skill metadata identify the same release."""
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class SkillVersionTests(unittest.TestCase):
    def test_version_is_consistent(self):
        version = (ROOT/'VERSION').read_text(encoding='ascii').strip()
        self.assertRegex(version, r'^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$')
        header = (ROOT/'SKILL.md').read_text(encoding='utf8').split('---', 2)[1]
        self.assertRegex(header, rf'(?m)^metadata:\s*\n  version: "{re.escape(version)}"$')
        cli = subprocess.check_output([sys.executable,str(ROOT/'scripts/standalone_optics.py'),'--version'],text=True)
        self.assertEqual(cli.strip(), 'standalone-optics '+version)
