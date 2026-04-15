import yaml
import os

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as file:
        return yaml.safe_load(file)

def ensure_dirs(dirs):
    for d in dirs:
        os.makedirs(d, exist_ok=True)