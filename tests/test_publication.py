"""Focused checks of publication findings and actual Git exclusion behavior."""
from pathlib import Path
import subprocess
import tempfile
import unittest

from check_publication import audit, scan_text


class PublicationTests(unittest.TestCase):
    def test_home_path_is_reported_without_its_value(self):
        sample = '/' + 'Users' + '/example-person/project/file.py'
        result = scan_text(sample)
        self.assertEqual(result, [{'kind': 'local_home_path', 'line': 1}])
        self.assertNotIn(sample, str(result))

    def test_token_and_key_findings_do_not_echo_values(self):
        cases = [('AKIA' + 'X' * 16, 'aws_access_key_pattern'),
                 ('ghp_' + 'x' * 40, 'github_token_pattern'),
                 ('-----BEGIN ' + 'PRIVATE KEY-----', 'private_key_header')]
        for text, kind in cases:
            with self.subTest(kind=kind):
                result = scan_text(text)
                self.assertEqual(result[0]['kind'], kind)
                self.assertNotIn(text, str(result))

    def test_version_metadata_and_fictional_ids_are_not_secrets(self):
        self.assertEqual(scan_text('Python 3.13.5; macOS arm64; synthetic-001'), [])

    def test_actual_git_rules_preserve_examples_and_exclude_private_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '.gitignore').write_text((Path(__file__).resolve().parents[1] / '.gitignore').read_text())
            files = ['README.md', '.env.example', 'examples/synthetic_accounts.csv',
                     'logs.d/aggregate.csv', '.private/original.json', '.aws/credentials',
                     '.ssh/id_ed25519', 'credentials.json', 'client_secret_example.json',
                     'private.pem', '.env.production', 'results/scores.csv', 'data/input.xls', 'scores-local.csv']
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('fictional fixture only')
            result = audit(root)
            self.assertTrue(result['passed'], result['findings'])
            self.assertEqual(set(result['files']), {'.gitignore', 'README.md', '.env.example',
                                                  'examples/synthetic_accounts.csv', 'logs.d/aggregate.csv'})

    def test_already_tracked_ignored_credential_file_is_flagged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / '.gitignore').write_text('.env.*\n')
            (root / '.env.production').write_text('fictional fixture, not a real credential')
            subprocess.run(['git', 'init', '--quiet', directory], check=True, capture_output=True)
            subprocess.run(['git', '-C', directory, 'add', '-f', '.env.production'], check=True, capture_output=True)
            result = audit(root)
            self.assertFalse(result['passed'])
            self.assertIn({'file': '.env.production', 'kind': 'credential_filename_candidate'}, result['findings'])


if __name__ == '__main__':
    unittest.main()
