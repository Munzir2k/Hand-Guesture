from pathlib import Path
import yaml

# config.py -> gesture_control -> src -> Code (project root)
ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None):
    """Load configs/config.yaml and make every entry under `paths` absolute."""
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else ROOT / p
    return cfg
