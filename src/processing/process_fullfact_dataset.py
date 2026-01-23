import os
import re
import json
import base64
import cv2
import shutil
from PIL import Image
from io import BytesIO
from src.utils.config_loader import load_config

# 1. 加载配置
cfg = load_config()

# 2. 替换硬编码路径
IMG_DIR = cfg['paths']['image_dir']             # data/blurred_images_economy
JSON_PATH = cfg['paths']['processed_dataset']   # 或者 raw_dataset，看这步是处理哪个

os.makedirs(IMG_DIR, exist_ok=True)

# IMG_DIR = "../../data/blurred_images_economy"
# JSON_PATH = "data/fullfact_dataset/fullfact_data_binary_filtered.jsonl"



###############################################################
# 1. 读取 JSON（用于修复 base64 图片）
###############################################################
def load_json_items(path):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        block = ""
        for line in f:
            if line.strip().startswith("{"):
                block = line
            else:
                block += line

            if line.strip().endswith("}"):
                try:
                    items.append(json.loads(block))
                except:
                    pass
    return items


###############################################################
# 2. 强化 base64 解码器
###############################################################
def robust_base64_decode(b64_string):
    try:
        b64_string = re.sub("^data:image/.+;base64,", "", b64_string)
        missing = len(b64_string) % 4
        if missing != 0:
            b64_string += "=" * (4 - missing)

        img_bytes = base64.b64decode(b64_string, validate=False)

        img = Image.open(BytesIO(img_bytes))
        img = img.convert("RGB")
        return img
    except:
        return None


###############################################################
# 3. 修复无扩展名 / 非法扩展名
###############################################################
def safe_rename(path):
    dirname = os.path.dirname(path)
    name = os.path.basename(path)

    if "." not in name:
        new_path = os.path.join(dirname, name + ".png")
    else:
        base, ext = os.path.splitext(name)
        if ext.lower() not in [".png", ".jpg", ".jpeg"]:
            new_path = os.path.join(dirname, base + ".png")
        else:
            return path  # ok

    # 处理文件名冲突
    if os.path.exists(new_path):
        base, ext = os.path.splitext(new_path)
        counter = 1
        while True:
            alt = f"{base}_{counter}{ext}"
            if not os.path.exists(alt):
                new_path = alt
                break
            counter += 1

    os.rename(path, new_path)
    print("[重命名]", name, "→", os.path.basename(new_path))
    return new_path


###############################################################
# 4. 检查 OpenCV 是否能读
###############################################################
def is_valid_image(path):
    img = cv2.imread(path)
    return img is not None


###############################################################
# 5. 重新生成 blur_ 文件（强制保证配对）
###############################################################
from src.processing.image_utils import blur_truth_label

def regenerate_blur(raw_path, blur_path):
    img = cv2.imread(raw_path)
    if img is None:
        print("[跳过坏图]", raw_path)
        return False

    changed = blur_truth_label(raw_path, blur_path)

    # 如果 blur 写出失败，则 fallback：直接复制 raw
    if not os.path.exists(blur_path):
        shutil.copy(raw_path, blur_path)
        print("[fallback] 复制 raw → blur:", blur_path)

    return True


###############################################################
# 主流程
###############################################################
def repair_all():
    print("\n===== 第 1 步：修复无扩展名 / 非法扩展名 =====")
    all_files = os.listdir(IMG_DIR)
    for f in all_files:
        full = os.path.join(IMG_DIR, f)
        if os.path.isfile(full):
            safe_rename(full)

    print("\n===== 第 2 步：检测坏图，并尝试从 JSON 恢复 base64 图片 =====")
    items = load_json_items(JSON_PATH)

    for f in os.listdir(IMG_DIR):
        if not f.startswith("raw_"):
            continue

        raw_path = os.path.join(IMG_DIR, f)

        if is_valid_image(raw_path):
            continue

        print("[坏图检测]", f)

        # 寻找 JSON 记录中的 base64
        base_name = f.replace("raw_", "").replace(".png", "")
        recovered = False

        for item in items:
            if "image_data" not in item:
                continue

            for img in item["image_data"]:
                src = img.get("image_src")
                if src and src.startswith("data:image") and base_name in f:
                    fixed_img = robust_base64_decode(src)
                    if fixed_img:
                        fixed_img.save(raw_path)
                        print("→ 成功恢复 base64:", f)
                        recovered = True
                    break
            if recovered:
                break

        if not recovered:
            print("→ 无法恢复，标记为不可用:", f)

    print("\n===== 第 3 步：重新生成所有 blur_ 文件 =====")
    for f in os.listdir(IMG_DIR):
        if not f.startswith("raw_"):
            continue

        raw_path = os.path.join(IMG_DIR, f)
        blur_path = os.path.join(IMG_DIR, f.replace("raw_", "blur_"))

        regenerate_blur(raw_path, blur_path)

    print("\n===== 修复完成！请重新运行 count_images.py 检查 =====")


if __name__ == "__main__":
    repair_all()
