"""Audit Git candidate files for local-only artifacts, home paths and token patterns."""
import argparse
from fnmatch import fnmatchcase
import json
from pathlib import Path
import re
import subprocess
import tempfile

PATTERNS = {
    'local_home_path': re.compile(r'/(?:Users|home)/[A-Za-z0-9._-]+/'),
    'aws_access_key_pattern': re.compile(r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b'),
    'github_token_pattern': re.compile(r'\b(?:ghp_|github_pat_)[A-Za-z0-9_]{30,}'),
    'openai_token_pattern': re.compile(r'\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{24,}'),
    'private_key_header': re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----'),
}
PRIVATE_DIRS = {'.venv', '.private', '.aws', '.ssh', 'data', 'results', 'artifacts', 'predictions', '__pycache__'}
PRIVATE_EXTENSIONS = {'.joblib', '.pt', '.npy', '.npz', '.pem', '.key', '.p12', '.pfx', '.xls', '.xlsx'}


def credential_filename(name):
    if name == '.env.example':
        return False
    return name in {'.env', '.netrc', 'credentials', 'id_rsa', 'id_ed25519'} or any(
        fnmatchcase(name, pattern) for pattern in ['.env.*', 'credentials*.json', 'secrets*.json',
                                                  'client_secret*.json', 'service-account*.json', 'service_account*.json'])


def scan_text(content):
    """Report category/line only; never include a possible secret's value."""
    return [{'kind': kind, 'line': content.count('\n', 0, match.start()) + 1}
            for kind, pattern in PATTERNS.items() for match in pattern.finditer(content)]


def candidate_files(root):
    root = Path(root).resolve()
    probe = subprocess.run(['git', '-C', str(root), 'rev-parse', '--show-toplevel'], capture_output=True, text=True)
    existing = probe.returncode == 0 and Path(probe.stdout.strip()).resolve() == root
    with tempfile.TemporaryDirectory(prefix='creditrisk-publication-') as directory:
        if existing:
            command = ['git', '-c', 'core.excludesfile=/dev/null', '-C', str(root)]
        else:
            subprocess.run(['git', 'init', '--quiet', directory], check=True, capture_output=True)
            command = ['git', '-c', 'core.excludesfile=/dev/null', '--git-dir', str(Path(directory) / '.git'), '--work-tree', str(root)]
        result = subprocess.run(command + ['ls-files', '--cached', '--others', '--exclude-standard', '-z'],
                                check=True, capture_output=True, cwd=root)
    return sorted(set(value for value in result.stdout.decode().split('\0') if value)), existing


def audit(root):
    root = Path(root).resolve()
    files, existing = candidate_files(root)
    findings = []
    for name in files:
        path = Path(name)
        if set(path.parts) & PRIVATE_DIRS or path.suffix.lower() in PRIVATE_EXTENSIONS:
            findings.append({'file': name, 'kind': 'local_artifact_candidate'})
        if credential_filename(path.name):
            findings.append({'file': name, 'kind': 'credential_filename_candidate'})
        target = root / path
        if target.is_symlink():
            findings.append({'file': name, 'kind': 'symlink_requires_manual_review'})
            continue
        try:
            content = target.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            continue
        except OSError:
            findings.append({'file': name, 'kind': 'unreadable_candidate'})
            continue
        findings.extend({'file': name, **finding} for finding in scan_text(content))
    return {'passed': not findings, 'candidate_file_count': len(files),
            'workspace_is_git_repository': existing, 'findings': findings, 'files': files,
            'scope': 'Git-tracked plus nonignored files; limited pattern checks, not an exhaustive security guarantee.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--list-files', action='store_true')
    args = parser.parse_args()
    result = audit(args.root)
    if not args.list_files:
        result.pop('files')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
