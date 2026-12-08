"""
"""
import yaml

def parse_yaml_file(file_path):
    """
    parse config of mediapipe model config and human landmarks 
    """
    try:
        # load by utf-8
        with open(file_path, 'r', encoding='utf-8') as file:
            data = yaml.safe_load(file)
        return data
    except FileNotFoundError:
        print(f"Error: Can not find '{file_path}' check the path.")
        return None
    except yaml.YAMLError as e:
        print(f"Error: YAML format error, detail: {e}")
        return None