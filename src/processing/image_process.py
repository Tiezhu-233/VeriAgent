# import os
# import re
# import json
# import base64
# import cv2
# import shutil
# from PIL import Image
# from io import BytesIO
# from src.utils.config_loader import load_config
#
# # 1. 加载配置
# cfg = load_config()
#
# # 2. 替换硬编码路径
# IMG_DIR = cfg['paths']['image_dir']
# JSON_PATH = cfg['paths']['processed_dataset']
#
# os.makedirs(IMG_DIR, exist_ok=True)
#
# # IMG_DIR = "../../data/blurred_images_economy"
# # JSON_PATH = "data/fullfact_dataset/fullfact_data_binary_filtered.jsonl"
#
#
# ###############################################################
# # 1. 读取 JSON（用于修复 base64 图片）
# ###############################################################
# def load_json_items(path):
#     items = []
#     with open(path, "r", encoding="utf-8") as f:
#         block = ""
#         for line in f:
#             if line.strip().startswith("{"):
#                 block = line
#             else:
#                 block += line
#
#             if line.strip().endswith("}"):
#                 try:
#                     items.append(json.loads(block))
#                 except:
#                     pass
#     return items
#
#
# ###############################################################
# # 2. 强化 base64 解码器
# ###############################################################
# def robust_base64_decode(b64_string):
#     try:
#         b64_string = re.sub("^data:image/.+;base64,", "", b64_string)
#         missing = len(b64_string) % 4
#         if missing != 0:
#             b64_string += "=" * (4 - missing)
#
#         img_bytes = base64.b64decode(b64_string, validate=False)
#
#         img = Image.open(BytesIO(img_bytes))
#         img = img.convert("RGB")
#         return img
#     except:
#         return None
#
#
# ###############################################################
# # 3. 修复无扩展名 / 非法扩展名
# ###############################################################
# def safe_rename(path):
#     dirname = os.path.dirname(path)
#     name = os.path.basename(path)
#
#     if "." not in name:
#         new_path = os.path.join(dirname, name + ".png")
#     else:
#         base, ext = os.path.splitext(name)
#         if ext.lower() not in [".png", ".jpg", ".jpeg"]:
#             new_path = os.path.join(dirname, base + ".png")
#         else:
#             return path  # ok
#
#     # 处理文件名冲突
#     if os.path.exists(new_path):
#         base, ext = os.path.splitext(new_path)
#         counter = 1
#         while True:
#             alt = f"{base}_{counter}{ext}"
#             if not os.path.exists(alt):
#                 new_path = alt
#                 break
#             counter += 1
#
#     os.rename(path, new_path)
#     print("[重命名]", name, "→", os.path.basename(new_path))
#     return new_path
#
#
# ###############################################################
# # 4. 检查 OpenCV 是否能读
# ###############################################################
# def is_valid_image(path):
#     img = cv2.imread(path)
#     return img is not None
#
#
# ###############################################################
# # 5. 重新生成 blur_ 文件（强制保证配对）
# ###############################################################
# from src.processing.image_utils import blur_truth_label
#
# def regenerate_blur(raw_path, blur_path):
#     img = cv2.imread(raw_path)
#     if img is None:
#         print("[跳过坏图]", raw_path)
#         return False
#
#     changed = blur_truth_label(raw_path, blur_path)
#
#     # 如果 blur 写出失败，则 fallback：直接复制 raw
#     if not os.path.exists(blur_path):
#         shutil.copy(raw_path, blur_path)
#         print("[fallback] 复制 raw → blur:", blur_path)
#
#     return True
#
#
# ###############################################################
# # 主流程
# ###############################################################
# def repair_all():
#     print("\n===== 第 1 步：修复无扩展名 / 非法扩展名 =====")
#     all_files = os.listdir(IMG_DIR)
#     for f in all_files:
#         full = os.path.join(IMG_DIR, f)
#         if os.path.isfile(full):
#             safe_rename(full)
#
#     print("\n===== 第 2 步：检测坏图，并尝试从 JSON 恢复 base64 图片 =====")
#     items = load_json_items(JSON_PATH)
#
#     for f in os.listdir(IMG_DIR):
#         if not f.startswith("raw_"):
#             continue
#
#         raw_path = os.path.join(IMG_DIR, f)
#
#         if is_valid_image(raw_path):
#             continue
#
#         print("[坏图检测]", f)
#
#         # 寻找 JSON 记录中的 base64
#         base_name = f.replace("raw_", "").replace(".png", "")
#         recovered = False
#
#         for item in items:
#             if "image_data" not in item:
#                 continue
#
#             for img in item["image_data"]:
#                 src = img.get("image_src")
#                 if src and src.startswith("data:image") and base_name in f:
#                     fixed_img = robust_base64_decode(src)
#                     if fixed_img:
#                         fixed_img.save(raw_path)
#                         print("→ 成功恢复 base64:", f)
#                         recovered = True
#                     break
#             if recovered:
#                 break
#
#         if not recovered:
#             print("→ 无法恢复，标记为不可用:", f)
#
#     print("\n===== 第 3 步：重新生成所有 blur_ 文件 =====")
#     for f in os.listdir(IMG_DIR):
#         if not f.startswith("raw_"):
#             continue
#
#         raw_path = os.path.join(IMG_DIR, f)
#         blur_path = os.path.join(IMG_DIR, f.replace("raw_", "blur_"))
#
#         regenerate_blur(raw_path, blur_path)
#
#     print("\n===== 修复完成！请重新运行 count_images.py 检查 =====")
#
#
# if __name__ == "__main__":
#     repair_all()
import os
import re
import json
import base64
import cv2
import shutil
from PIL import Image
from io import BytesIO
from src.utils.config_loader import load_config
from src.processing.image_utils import blur_truth_label  # 确保导入

# 1. 加载配置
cfg = load_config()

# 2. 替换硬编码路径
IMG_DIR = cfg['paths']['image_dir']
JSON_PATH = cfg['paths']['filtered_dataset']

os.makedirs(IMG_DIR, exist_ok=True)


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
def regenerate_blur(raw_path, blur_path):
    img = cv2.imread(raw_path)
    if img is None:
        print("[跳过坏图]", raw_path)
        return False

    # 调用 image_utils 进行模糊检测和处理
    changed = blur_truth_label(raw_path, blur_path)

    # === [修改] 打印处理信息 ===
    file_name = os.path.basename(raw_path)
    if changed:
        print(f"[Blur处理] 命中并模糊: {file_name}")
    else:
        print(f"[Blur处理] 未检测到标签 (原样复制): {file_name}")
    # ==========================

    # 如果 blur 写出失败（或者未改变逻辑导致未写出），则 fallback：直接复制 raw
    # image_utils 里的 blur_truth_label 通常会写出文件，这里是双重保险
    if not os.path.exists(blur_path):
        shutil.copy(raw_path, blur_path)
        # print("[fallback] 复制 raw → blur:", blur_path)

    return True


###############################################################
# 6. 导出新的 JSONL 文件
###############################################################
def export_filtered_jsonl(items, img_dir, output_path):
    print(f"正在生成新的数据集: {output_path}")
    count = 0

    for i, item in enumerate(items):
        # 尝试获取 claim_id，如果不存在则使用索引（需注意这可能与 download 脚本的逻辑有偏差）
        claim_id = item.get('claim_id')

        # 只有当存在 image_data 时才处理
        if "image_data" in item and isinstance(item["image_data"], list):
            for idx, img_info in enumerate(item["image_data"]):
                # 构造预期的 blur 文件名
                # 命名规则需与 image_download.py 保持一致: raw_{claim_id}_{idx}.png
                # 对应的 blur 文件名: blur_{claim_id}_{idx}.png

                # 如果 claim_id 缺失，download 脚本可能用了 unknown_{line_num}
                # 这里做个简单的 fallback，优先使用 claim_id
                cid_str = claim_id if claim_id else f"unknown_{i}"

                blur_filename = f"blur_{cid_str}_{idx}.png"
                blur_full_path = os.path.join(img_dir, blur_filename)

                # 检查文件是否存在
                if os.path.exists(blur_full_path):
                    # 更新 item
                    img_info["blurred_image"] = blur_full_path
                    count += 1
                else:
                    # 如果找不到 blur 文件，可能原图下载失败或命名不匹配
                    pass

    # 写入新文件
    with open(output_path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"导出完成！共更新了 {count} 张图片的路径信息。")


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

        # 这里会调用 regenerate_blur，并打印处理的图像名
        regenerate_blur(raw_path, blur_path)

    print("\n===== 第 4 步：输出 filtered JSONL (包含 blurred_image 路径) =====")
    # 定义输出文件名
    output_json_name = "full_fact_image_processed.jsonl"
    # 保存到与原 JSON 相同的目录下，或者直接保存到项目根目录
    # 这里选择保存到 JSON_PATH 同级目录
    output_dir = os.path.dirname(JSON_PATH)
    output_json_path = os.path.join(output_dir, output_json_name)

    export_filtered_jsonl(items, IMG_DIR, output_json_path)

    print("\n===== 全部修复及导出完成！ =====")


if __name__ == "__main__":
    repair_all()