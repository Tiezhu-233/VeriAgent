import json


def check_file(path):
    print(f"🔍 Checking {path}...")
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    error_count = 0
    for i, item in enumerate(data):
        # Qwen 格式: item['messages'][0]['content'][0]['image']
        try:
            msgs = item['messages']
            content = msgs[0]['content']
            img_entry = next((c for c in content if c['type'] == 'image'), None)

            if not img_entry:
                print(f"❌ Index {i}: No image entry found!")
                error_count += 1
                continue

            img_path = img_entry.get('image')
            if img_path is None:
                print(f"❌ Index {i}: Image path is NULL/None!")
                error_count += 1
            elif not isinstance(img_path, str):
                print(f"❌ Index {i}: Image path is not a string! Found: {type(img_path)}")
                error_count += 1
            elif img_path.strip() == "":
                print(f"❌ Index {i}: Image path is empty string!")
                error_count += 1

        except Exception as e:
            print(f"❌ Index {i}: Malformed structure - {e}")
            error_count += 1

    if error_count == 0:
        print("✅ No errors found in this file.")
    else:
        print(f"⚠️ Found {error_count} bad entries.")


check_file("data_qwen/train_qwen.json")