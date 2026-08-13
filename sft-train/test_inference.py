"""
SFT模型推理测试
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BASE_MODEL_PATH = "/home/chenxiang.101/workspace/checkpoints/Qwen3.5-0.8B"
LORA_PATH = "/home/chenxiang.101/agents/agent_rl/sft-train/outputs/final_lora"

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

def generate_response(model, tokenizer, messages, max_new_tokens=512):
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    return response

if __name__ == "__main__":
    model, tokenizer = load_model()
    test_system_prompt = """You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. You may call one or more functions to assist with the user query. Don't make assumptions about what values to plug into functions.
<tools>
[{"type": "function", "function": {"name": "get_weather", "description": "查询指定城市的天气", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "城市名称"}}, "required": ["city"]}}}]
</tools>
For each function call return a json object with function name and arguments within <tool_call></tool_call> tags.
"""
    
    test_cases = [
        "帮我查询北京今天的天气怎么样？",
        "上海明天天气如何？"
    ]
    
    print("\n" + "="*80)
    print("SFT函数调用模型推理测试")
    print("="*80)
    for i, query in enumerate(test_cases):
        print(f"\n=== 测试用例 {i+1} ===")
        print(f"用户query: {query}")
        messages = [
            {"role": "system", "content": test_system_prompt},
            {"role": "user", "content": query}
        ]
        response = generate_response(model, tokenizer, messages)
        print(f"\n模型输出:\n{response}")
        print("-"*80)
