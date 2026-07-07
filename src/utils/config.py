'''
Supports training by loading a YAML file into a dictionary.
Validates that required sections are present in the YAML and throws an error if any are missing.
'''
import yaml
import os

def load_config(config_path):
    # Ensure the configuration file exists before loading it
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file couldn't be found at {config_path}")
    
    # Parse YAML into a Python dictionary
    with open(config_path, 'r') as c:
        config = yaml.safe_load(c)

    # Verify all required top-level sections are provided
    sections_needed = ['seed', 'model', 'training', 'dataset', 'mlflow']
    missing = [s for s in sections_needed if s not in config]
    if missing:
        raise ValueError(f"Missing required sections in config: {', '.join(missing)}")
    return config

def flatten_config(config):
    # Flatten nested dictionaries into dot-separated key-value pairs.
    flat_config = {}

    def _flatten(prefix, value):
        if isinstance(value, dict):
            # Recursively flatten nested dictionaries
            for key, nested_value in value.items():
                next_prefix = f"{prefix}.{key}" if prefix else str(key)
                _flatten(next_prefix, nested_value)
        else:
            flat_config[prefix] = value

    _flatten("", config)
    return flat_config
