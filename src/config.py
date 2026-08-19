import yaml

def load_config(config_path="configs/default.yaml"):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


#yaml.safe_load() is a function in the PyYAML Python library used to parse YAML data into native Python types safely. Unlike the traditional yaml.load(), it prevents security vulnerabilities by restricting the parser from executing arbitrary Python code embedded in the YAML file.

def save_config(config, config_path="configs/default.yaml"):
    with open(config_path, 'w') as f:
        yaml.dump(config, f)
    