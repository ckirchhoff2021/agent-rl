#!/usr/bin/env python3
"""
Inference script for trained GRPO/OPD models.

Usage:
    python infer.py --model_path ./outputs/grpo_qwen0.5b/best_model --prompt "What is 2+2?"
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


def parse_args():
    parser = argparse.ArgumentParser(description="Inference with trained model")
    parser.add_argument("--model_path", type=str, required=True, help="Path to trained model (LoRA adapter or full model)")
    parser.add_argument("--base_model", type=str, default=None, help="Base model path (if model_path is LoRA adapter)")
    parser.add_argument("--prompt", type=str, default="What is 2 + 2?", help="Input prompt")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--system_prompt", type=str, default="You are a helpful assistant.")
    parser.add_argument("--num_samples", type=int, default=1, help="Number of samples to generate")
    return parser.parse_args()


def format_prompt(system_prompt: str, user_prompt: str) -> str:
    return f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"


def main():
    args = parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading model from: {args.model_path}")
    
    # Determine if it's a LoRA adapter
    import os
    is_lora = os.path.exists(os.path.join(args.model_path, "adapter_config.json"))
    
    if is_lora:
        base_path = args.base_model or "Qwen/Qwen2.5-0.5B-Instruct"
        print(f"Loading base model: {base_path}")
        tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            base_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
            device_map=device,
        )
        model = PeftModel.from_pretrained(model, args.model_path)
        model = model.merge_and_unload()
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
            device_map=device,
        )
    
    model.eval()
    
    # Format prompt
    prompt = format_prompt(args.system_prompt, args.prompt)
    print(f"\nPrompt:\n{prompt}")
    
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    print(f"\nGenerating {args.num_samples} response(s)...\n")
    
    for i in range(args.num_samples):
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"Response {i+1}:\n{response}\n")
        print("-" * 60)


if __name__ == "__main__":
    main()