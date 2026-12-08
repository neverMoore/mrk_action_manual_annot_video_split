
"""
filename: test_yaml_config.py
spec: test landmarks/config.yaml file.
author: mabei
e-mail: mabei@mrkach.com, mabei2011@outlook.com
"""


import yaml
import json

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

if __name__ == "__main__":
    yaml_file = "E:/00projects/mediapipe/atlas_loop/landmarks/cfg_model.yaml"
    yaml_file = "landmarks/cfg_model.yaml"
    
    cfg_data = parse_yaml_file(yaml_file)

    # 2. 提取并打印分类关键点数据
    if cfg_data:
        print('---- model config ----')
        if 'model_complexity' in cfg_data:
            print(f"model complexity: {cfg_data['model_complexity']}")
        else:
            print(f"model complexity: Need to set")
        if 'model_asset' in cfg_data:
            print(f"model asset: {cfg_data['model_asset']}")
        else:
            print(f"model asset: Need to set")
        if 'running_mode' in cfg_data:
            print(f"model running mode: {cfg_data['running_mode']}")
        else:
            print(f"model running mode: Need to set")
        if 'num_poses' in cfg_data:
            print(f"model detect pose number: {cfg_data['num_poses']}")
        else:
            print(f"model detect pose number: Need to set")
        
        print('---- landmarks info ----')
        if 'num_landmarks' in cfg_data:
            print(f"total landmarks number: {cfg_data['num_landmarks']}")
        else:
            print(f"num_landmarks: Need to set, max num is 33")
        if 'landmarks' in cfg_data:
            print(f"landmarks:")
            landmarks = cfg_data['landmarks']
            if 'head' in landmarks:
                print(f"\t--- head info is usable---")
                print(f"\tnose: {landmarks['head']['nose']}")
                print(f"\teys: {landmarks['head']['eye']}")
                print(f"\tmouth: {landmarks['head']['mouth']}")
            else:
                print(f'no head info usable')
            if 'body' in landmarks:
                print(f"\t--- body info is usable---")
                print(f"\thand: {landmarks['body']['hand']}")
                print(f"\tarm: {landmarks['body']['arm']}")
                if 'trunk' in landmarks['body']:
                    print('\ttrunk:')
                    print(f'\t  shoulder: {landmarks['body']['trunk']['shoulder']}')
                    print(f'\t  hip: {landmarks['body']['trunk']['hip']}')
                else:
                    print(f'No trunk infos')
                print(f'\tleg: {landmarks['body']['leg']}')
                print(f'\tfoot: {landmarks['body']['foot']}')
            else:
                print(f'no body info usable')
        else:
            print(f"no landmarks info")