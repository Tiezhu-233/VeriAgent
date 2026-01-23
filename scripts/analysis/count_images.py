import os

IMG_DIR = "../../data/blurred_images_economy"

raw_files = set()
blur_files = set()

# 收集 raw_ 和 blur_ 文件
for fname in os.listdir(IMG_DIR):
    if fname.lower().startswith("raw_"):
        raw_files.add(fname.replace("raw_", ""))
    elif fname.lower().startswith("blur_"):
        blur_files.add(fname.replace("blur_", ""))

# 匹配统计
matched = raw_files & blur_files
raw_only = raw_files - blur_files
blur_only = blur_files - raw_files

print("======= 统计结果 =======")
print(f"共有 raw_ 文件: {len(raw_files)}")
print(f"共有 blur_ 文件: {len(blur_files)}")
print(f"成功配对的文件数: {len(matched)}")
print()

print("======= raw_ 有但 blur_ 没有的文件 =======")
for f in sorted(raw_only):
    print("raw_" + f)

print()

print("======= blur_ 有但 raw_ 没有的文件 =======")
for f in sorted(blur_only):
    print("blur_" + f)

print("\nDone.")
