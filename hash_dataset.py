import hashlib, json, os

def get_file_hash(filepath):
    """計算單一檔案的 SHA-256"""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()

def build_merkle_root(filepaths):
    """構建 Merkle Tree 並返回 Root Hash"""
    # 1. 獲取所有葉節點 (檔案 Hash)，並排序確保順序固定
    hashes = [get_file_hash(fp) for fp in sorted(filepaths)]
    
    # 2. 兩兩合併，直到只剩一個 Root
    while len(hashes) > 1:
        if len(hashes) % 2 != 0:
            hashes.append(hashes[-1]) # 奇數節點時，複製最後一個
        
        next_level = []
        for i in range(0, len(hashes), 2):
            # 將兩個 hex 字串拼接後再進行 SHA-256
            combined = hashes[i] + hashes[i+1]
            next_level.append(hashlib.sha256(combined.encode()).hexdigest())
        hashes = next_level
        
    return hashes[0]

# 定義你的多個檔案清單
dataset_files = ["train_1.jsonl", "train_2.jsonl", "val.jsonl"]

# 計算 Merkle Root
merkle_root_hex = "0x" + build_merkle_root(dataset_files)

# 計算總大小
total_size = sum(os.path.getsize(fp) for fp in dataset_files)

metadata = {
    "dataset_hash": merkle_root_hex,
    "contributor_id": "student_001",
    "dataset_name": "multi_file_dataset",
    "version": "1.0",
    "size_bytes": total_size,
    "files": dataset_files # 可選：記錄包含哪些檔案
}

with open("dataset_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

print(f"✅ Merkle Root 已生成: {merkle_root_hex}")
print(f"✅ 包含檔案: {dataset_files}")