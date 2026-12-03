"""Executable model formats require acknowledgement before deserialization."""
from pathlib import Path
import io


def load_model_bytes(content,filename,*,trusted=False):
    if trusted is not True:
        raise ValueError('Model loading can execute code. Only load a model you trust; explicitly set trusted_model=true or use --trust-model.')
    if not content:raise ValueError('Model file is empty')
    extension=Path(filename).suffix.lower()
    if extension not in ('.pkl','.pickle','.joblib'):
        raise ValueError('Supported trusted model formats: .pkl, .pickle, .joblib')
    import joblib
    return joblib.load(io.BytesIO(content))


def load_model(path,*,trusted=False):
    if trusted is not True:return load_model_bytes(b'',str(path),trusted=False)
    source=Path(path)
    return load_model_bytes(source.read_bytes(),source.name,trusted=trusted)
