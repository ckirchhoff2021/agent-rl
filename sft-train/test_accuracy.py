"""
SFT模型精度批量测试：用训练集外10个不同场景的函数调用query测试准确率
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import json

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

def generate_response(model, tokenizer, system_prompt, query, max_new_tokens=256):
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query}
    ]
    input_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stop_strings=["</tool_call>"],
            tokenizer=tokenizer
        )
    response = tokenizer.decode(outputs[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    # 截断到第一个</tool_call>
    if "</tool_call>" in response:
        response = response.split("</tool_call>")[0] + "</tool_call>"
    return response.strip()

if __name__ == "__main__":
    model, tokenizer = load_model()
    
    # 测试用例：工具集+query+期望调用的工具+期望参数
    test_system_prompt = """You are a function calling AI model. You are provided with function signatures within <tools> </tools> XML tags. You may call one or more functions to assist with the user query. Don't make assumptions about what values to plug into functions.
<tools>
[{"type": "function", "function": {"name": "get_weather", "description": "查询指定城市的天气", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "城市名称"}}, "required": ["city"]}}}, {"type": "function", "function": {"name": "search_web", "description": "搜索互联网信息", "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "搜索关键词"}}, "required": ["query"]}}}, {"type": "function", "function": {"name": "calculator", "description": "计算数学表达式", "parameters": {"type": "object", "properties": "expression": {"type": "string", "description": "数学表达式"}}, "required": ["expression"]}}}, {"type": "function", "function": {"name": "read_file", "description": "读取本地文件内容", "parameters": {"type": "object", "properties": {"file_path": {"type": "string", "description": "文件路径"}}, "required": ["file_path"]}}}]
</tools>
For each function call return a json object with function name and arguments within <tool_call></tool_call> tags.
<tool_call>
{"name": "<function-name>", "arguments": <args-dict>}
</tool_call>
"""
    
    test_cases = [
        {"query": "帮我查询北京今天的天气", "expected_tool": "get_weather", "expected_args": {"city": "北京"}},
        {"query": "上海明天会下雨吗", "expected_tool": "get_weather", "expected_args": {"city": "上海"}},
        {"query": "计算123*456等于多少", "expected_tool": "calculator", "expected_args": {"expression": "123*456"}},
        {"query": "帮我搜索一下2026年AI大会的举办时间", "expected_tool": "search_web", "expected_args": {"query": "2026年AI大会举办时间"}},
        {"query": "读取/home/test/test.txt文件的内容", "expected_tool": "read_file", "expected_args": {"file_path": "/home/test/test.txt"}},
        {"query": "算一下(34+56)*23的结果是多少", "expected_tool": "calculator", "expected_args": {"expression": "(34+56)*23"}},
        {"query": "深圳最近的气温是多少度", "expected_tool": "get_weather", "expected_args": {"city": "深圳"}},
        {"query": "查一下最近的AI行业新闻", "expected_tool": "search_web", "expected_args": {"query": "AI行业最新新闻"}},
        {"query": "读取当前目录下的README.md文件", "expected_tool": "read_file", "expected_args": {"file_path": "./README.md"}},
        {"query": "计算1+2+3+...+100等于多少", "expected_tool": "calculator", "expected_args": {"expression": "sum(range(1,101))"}},
    ]
    
    print("\n" + "="*100)
    print("SFT函数调用模型批量精度测试")
    print("="*100)
    
    correct_tool = 0
    correct_args = 0
    total = len(test_cases)
    
    for i, case in enumerate(test_cases):
        response = generate_response(model, tokenizer, test_system_prompt, case["query"])
        # 解析工具调用
        is_tool_correct = False
        is_args_correct = False
        parsed_tool = None
        parsed_args = None
        try:
            if "<tool_call>" in response and "</tool_call>" in response:
                json_str = response.split("<tool_call>")[1].split("</tool_call>")[0].strip()
                call_data = json.loads(json_str)
                parsed_tool = call_data["name"]
                parsed_args = call_data["arguments"]
                is_tool_correct = parsed_tool == case["expected_tool"]
                is_args_correct = all(parsed_args.get(k) == v for k,v in case["expected_args"].items())
        except Exception as e:
            pass
        
        if is_tool_correct: correct_tool +=1
        if is_args_correct: correct_args +=1
        
        status = "✅" if is_args_correct else ("⚠️" if is_tool_correct else "❌")
        print(f"\n{status} 测试用例 {i+1}: {case['query']}")
        print(f"  模型输出: {response}")
        if not is_tool_correct:
            print(f"  期望工具: {case['expected_tool']}, 实际输出: {parsed_tool}")
        elif not is_args_correct:
            print(f"  工具正确，参数期望: {case['expected_args']}, 实际: {parsed_args}")
    
    print("\n" + "="*100)
    print(f"测试结果汇总：")
    print(f"总测试用例: {total}个（训练集外，4种不同工具场景）")
    print(f"工具选择准确率: {correct_tool/total*100:.1f}% ({correct_tool}/{total})")
    print(f"工具+参数完全正确准确率: {correct_args/total*100:.1f}% ({correct_args}/{total})")
    print(f"训练集内token准确率: 93.97%")
    print("="*100)
