"""
多步DPO模型推理测试
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# 路径配置
BASE_MODEL_PATH = "/home/chenxiang.101/workspace/checkpoints/Qwen3.5-0.8B"
LORA_PATH = "/home/chenxiang.101/agents/agent_rl/outputs/final_lora"

def load_model():
    print("加载基础模型和LoRA权重...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=bnb_config,
    )
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model.eval()
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_new_tokens=512):
    # 构造对话消息
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    return response

if __name__ == "__main__":
    model, tokenizer = load_model()
    
    test_prompts = [
        # 单步工具调用测试
        "请调用合适的工具完成以下任务：calculator相关任务，计算2+3等于几",
        # 多步代码任务测试
        "写一个Python脚本计算1到100的和，保存为sum.py并运行，输出结果",
        # 多步搜索任务测试
        "搜索2026年北京AI大会的举办时间和地点，总结结果"
    ]
    
    print("\n" + "="*80)
    print("多步DPO模型推理测试")
    print("="*80)
    for i, prompt in enumerate(test_prompts):
        print(f"\n=== 测试用例 {i+1} ===")
        print(f"用户prompt: {prompt}")
        print(f"\n模型输出:")
        response = generate_response(model, tokenizer, prompt)
        print(response)
        print("-"*80)
