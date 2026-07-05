'''
Supports training by loading a YAML file into a dictionary.
Validates that required sections are present in the YAML and throws an error if any are missing.
'''
import yaml
import os

def load_config(config_path):
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file couldn't be found at {config_path}")
    
    with open(config_path, 'r') as c:
        config = yaml.safe_load(c)

    sections_needed = ['seed', 'model', 'training', 'dataset', 'mlflow']
    missing = [s for s in sections_needed if s not in config]
    if missing:
        raise ValueError(f"Missing required sections in config: {', '.join(missing)}")
    return config
