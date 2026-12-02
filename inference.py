import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

MODEL_ID = "unsloth/Llama-3.1-8B-Instruct"
ADAPTER_PATH = "./llama31-8b-qlora-provenance-final" # 你微調後儲存的資料夾

# 4-bit 配置 (節省顯存)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("載入 Tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

# 測試問題（取自你的 train_2.jsonl）
prompt = "### Instruction:\nWhat is the capital of Japan?\n\n### Response:\n"

def generate_response(model, prompt_text, max_new_tokens=50):
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=max_new_tokens, 
            temperature=0.1, # 降低隨機性，讓結果穩定
            do_sample=True
        )
    # 只截取模型生成的 Response 部分
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("### Response:\n")[-1].strip()

# ==========================================
# 1. 測試原始模型 (Base Model)
# ==========================================
print("\n--- 載入原始模型 (Base) ---")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto", torch_dtype=torch.float16
)
base_response = generate_response(base_model, prompt)
print(f"🤖 原始模型回答: {base_response}")

# 釋放記憶體 (為載入微調模型做準備)
del base_model
torch.cuda.empty_cache()

# ==========================================
# 2. 測試微調後的模型 (LoRA Model)
# ==========================================
print("\n--- 載入微調後模型 (Base + LoRA) ---")
ft_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto", torch_dtype=torch.float16
)
ft_model = PeftModel.from_pretrained(ft_model, ADAPTER_PATH)

ft_response = generate_response(ft_model, prompt)
print(f"🎯 微調後模型回答: {ft_response}")

print("\n=========================================")
print("🔥 對比總結：")
print(f"原始模型: {base_response}")
print(f"微調模型: {ft_response}")
print("=========================================")