import json
import os

# ================= 配置 =================
# 1. 你的源文件路径 (请确保你下载的文件名叫这个，或者修改这里)
SOURCE_FILE = "raw_data/HuatuoGPT_sft_data_v1.jsonl" 
# 2. 转换后的目标路径
TARGET_FILE = "data/huatuo_train.json"

def convert():
    print(f"正在读取源文件: {SOURCE_FILE} ...")
    
    if not os.path.exists(SOURCE_FILE):
        print(f"❌ 错误: 找不到文件 {SOURCE_FILE}")
        print("请确保你已经在 LLaMA-Factory 下创建了 raw_data 文件夹并放入了下载的数据。")
        return

    converted_data = []
    
    with open(SOURCE_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            try:
                item = json.loads(line)
                
                # Huatuo 数据集通常的字段可能是 'data' 列表或者是直接的 'question'/'answer'
                # 这里做兼容处理
                instruction = ""
                output = ""
                
                # 情况 A: 如果是多轮对话格式 (ShareGPT)
                if "data" in item and isinstance(item["data"], list):
                    # 我们取第一轮问答作为训练数据 (SFT通常取单轮或多轮拼接)
                    # 这里简化处理：取第一条用户问和第一条医生答
                    if len(item["data"]) >= 2:
                        instruction = item["data"][0] # 用户
                        output = item["data"][1]      # 医生
                
                # 情况 B: 也就是最常见的 question/answer 键值对
                elif "question" in item and "answer" in item:
                    instruction = item["question"]
                    output = item["answer"]
                    
                # 情况 C: 已经是 instruction/output
                elif "instruction" in item and "output" in item:
                    instruction = item["instruction"]
                    output = item["output"]

                # 只有当提取成功时才加入
                if instruction and output:
                    converted_data.append({
                        "instruction": instruction,
                        "input": "", # 医疗问答通常不需要 input 字段
                        "output": output
                    })
            except Exception as e:
                print(f"跳过一行错误数据: {e}")
                continue

    # 保存
    print(f"正在保存转换后的数据到: {TARGET_FILE} ...")
    with open(TARGET_FILE, 'w', encoding='utf-8') as f:
        json.dump(converted_data, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 转换完成！共处理 {len(converted_data)} 条数据。")
    print("下一步：请去 data/dataset_info.json 注册这个文件。")

if __name__ == "__main__":
    convert()