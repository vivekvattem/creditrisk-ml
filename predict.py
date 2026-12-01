"""Score a feature-only CSV using a trusted, locally trained CreditRisk ML run."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from train import FEATURE_COLUMNS, TARGETS, engineer, load_neural

MODEL_NAMES = ['random_forest', 'pytorch_mlp']
CATEGORY_CODES = {'SEX': {1, 2}, 'EDUCATION': set(range(7)), 'MARRIAGE': set(range(4))}


def read_inputs(path):
    """Require the raw UCI feature schema; blanks use fitted imputation later."""
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.reader(handle, strict=True)
        try:
            header = next(reader, None)
            if not header:
                raise ValueError('CSV is empty or has no header.')
            if len(header) != len(set(header)):
                raise ValueError('CSV has duplicate column names; each field must appear once.')
            if set(header) & set(TARGETS):
                raise ValueError('Target columns are not accepted for inference; remove the outcome column.')
            missing = sorted(set(FEATURE_COLUMNS) - set(header))
            extra = sorted(set(header) - set(FEATURE_COLUMNS) - {'ID'})
            if missing or extra:
                raise ValueError(f'CSV schema mismatch. Missing fields: {missing}. Unexpected fields: {extra}.')
            rows = []
            for number, row in enumerate(reader, start=1):
                if len(row) != len(header):
                    raise ValueError(f'CSV data row {number} has {len(row)} fields; expected {len(header)}.')
                rows.append(row)
        except csv.Error as exc:
            raise ValueError(f'Malformed CSV: {exc}') from exc
    if not rows:
        raise ValueError('CSV contains a header but no data rows.')
    frame = pd.DataFrame(rows, columns=header)
    features = pd.DataFrame(index=frame.index)
    for column in FEATURE_COLUMNS:
        text = frame[column].str.strip()
        values = text.mask(text.eq(''))
        numbers = pd.to_numeric(values, errors='coerce')
        invalid = (values.notna() & numbers.isna()) | np.isinf(numbers)
        if invalid.any():
            positions = (np.flatnonzero(invalid.to_numpy())[:5] + 1).tolist()
            raise ValueError(f'Invalid numeric value in {column} at CSV data row(s) {positions}; use finite numbers or blank cells.')
        features[column] = numbers.astype(float)
    for column, allowed in CATEGORY_CODES.items():
        if (~features[column].isin(allowed) & features[column].notna()).any():
            raise ValueError(f'Invalid {column} code; allowed codes are {sorted(allowed)} or blank.')
    for column in ['AGE', 'PAY_0'] + [f'PAY_{i}' for i in range(2, 7)]:
        values = features[column].dropna()
        if (values % 1 != 0).any():
            raise ValueError(f'{column} must contain integer values or blanks.')
        if column == 'AGE' and (values <= 0).any():
            raise ValueError('AGE must be positive or blank.')
        if column != 'AGE' and (~values.between(-2, 9)).any():
            raise ValueError(f'{column} must be an integer from -2 through 9, or blank.')
    if (features.LIMIT_BAL.dropna() <= 0).any():
        raise ValueError('LIMIT_BAL must be positive or blank.')
    return features, frame['ID'].copy() if 'ID' in frame else None


def checked_artifact(run, entry):
    name = entry.get('file', '')
    if not name or Path(name).name != name:
        raise ValueError('Manifest artifact names must be filenames within the run directory.')
    path = run / name
    if not path.is_file():
        raise FileNotFoundError(f'Required artifact is missing: {path}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry.get('sha256'):
        raise ValueError(f'Artifact checksum mismatch for {name}; use files from the same trusted training run.')
    return path


def load_bundle(run, model_name='random_forest'):
    run = Path(run)
    path = run / 'inference_manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found. Train into a new output directory to create a packaged run.')
    manifest = json.loads(path.read_text())
    if manifest.get('format_version') != 1 or manifest.get('raw_feature_columns') != FEATURE_COLUMNS:
        raise ValueError('Unsupported manifest version or raw feature schema.')
    if manifest.get('feature_engineering') != 'four_features_v1':
        raise ValueError('Unsupported feature-engineering configuration.')
    threshold = manifest.get('threshold')
    if not isinstance(threshold, (int, float)) or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('Manifest threshold must be a finite number between zero and one.')
    if model_name not in MODEL_NAMES or model_name not in manifest.get('models', {}):
        raise ValueError(f'Model {model_name} is unavailable in this run; train without --skip-torch for the MLP.')
    if manifest.get('packages', {}).get('scikit-learn') != importlib.metadata.version('scikit-learn'):
        raise ValueError('scikit-learn version differs from the saved run; recreate its locked environment.')
    prep_path = checked_artifact(run, manifest['preprocessor'])
    model_path = checked_artifact(run, manifest['models'][model_name])
    checked_artifact(run, manifest['training_results'])
    prep = joblib.load(prep_path)
    if model_name == 'pytorch_mlp':
        import torch
        torch.set_num_threads(2)
        model, checkpoint = load_neural(model_path, 'cpu')
        if checkpoint['input_dim'] != manifest['transformed_features']:
            raise ValueError('Checkpoint input dimension does not match manifest preprocessing.')
    else:
        model = joblib.load(model_path)
        if list(model.classes_) != [0, 1] or model.n_features_in_ != manifest['transformed_features']:
            raise ValueError('Forest classes or input dimension do not match the inference configuration.')
    return prep, model, manifest


def score_csv(run, input_path, output_path, model_name='random_forest', batch_size=1024):
    if batch_size < 1:
        raise ValueError('batch_size must be at least 1')
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Output must differ from the input CSV.')
    if output_path.suffix.lower() != '.csv':
        raise ValueError('Output must have a .csv extension.')
    prep, model, manifest = load_bundle(run, model_name)
    features, identifiers = read_inputs(input_path)
    parts = []
    for start in range(0, len(features), batch_size):
        transformed = prep.transform(engineer(features.iloc[start:start + batch_size]))
        if transformed.shape[1] != manifest['transformed_features'] or not np.isfinite(transformed).all():
            raise ValueError('Preprocessing produced an invalid shape or non-finite features.')
        if model_name == 'pytorch_mlp':
            import torch
            with torch.no_grad():
                scores = torch.sigmoid(model(torch.as_tensor(transformed, dtype=torch.float32)).squeeze(1)).numpy()
        else:
            scores = model.predict_proba(transformed)[:, 1]
        parts.append(scores)
    scores = np.concatenate(parts)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Model produced invalid scores.')
    result = pd.DataFrame({'row_number': np.arange(1, len(scores) + 1), 'default_score': scores,
                           'prediction': (scores >= manifest['threshold']).astype(int),
                           'model': model_name, 'threshold': manifest['threshold']})
    if identifiers is not None:
        result.insert(1, 'ID', identifiers)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--input', type=Path, required=True, help='Feature-only CSV; see examples/synthetic_accounts.csv')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--model', choices=MODEL_NAMES, default='random_forest')
    ap.add_argument('--batch-size', type=int, default=1024)
    args = ap.parse_args()
    try:
        result = score_csv(args.run, args.input, args.output, args.model, args.batch_size)
    except (ValueError, OSError, RuntimeError) as exc:
        ap.error(str(exc))
    print(f'Scored {len(result)} rows with {args.model} on CPU at threshold {result.threshold.iloc[0]:.2f}; output: {args.output}')


if __name__ == '__main__':
    main()
