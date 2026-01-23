import yaml
import os


def load_config(config_path=None):
    # 如果没有指定路径，默认寻找项目根目录下的 config/config.yaml
    if config_path is None:
        # 获取当前脚本所在目录 (src/utils)
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 回退两层到项目根目录，再进入 config 文件夹
        project_root = os.path.dirname(os.path.dirname(current_dir))
        config_path = os.path.join(project_root, "config", "config.yaml")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)