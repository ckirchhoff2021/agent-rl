#!/usr/bin/env python3
"""
数学模型评估脚本 —— DeepMath-103K 测试集精度评估

用途：评估 /home/chenxiang.101/workspace/checkpoints/Qwen3.5-4B 在
      DeepMath-103K 测试集（5152题）上的答案准确率。

方法：
  1. 加载模型（bf16，默认单卡）
  2. 加载测试集 parquet
  3. 用模型自带 chat template 格式化 prompt
  4. 逐批生成回答
  5. 提取模型回答中的最后一个数学表达式作为预测答案
  6. 提取参考答案
  7. 用 sympy 做数学等价比较（数值/代数/分数/表达式）
  8. 统计精度，保存详细结果到 JSONL

用法：
  python evaluate_deepmath.py \
      --model_path /home/chenxiang.101/workspace/checkpoints/Qwen3.5-4B \
      --data_path /home/chenxiang.101/workspace/datas/rl/DeepMath-103K/data/test-00000-of-00001.parquet \
      --output ./outputs/eval_qwen3.5_4b_deepmath.jsonl \
      --batch_size 8 \
      --max_new_tokens 2048

  # 快速测试（只跑前N题）
  python evaluate_deepmath.py --max_samples 100
"""

import argparse
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# 答案提取 & 规范化
# ---------------------------------------------------------------------------

# 匹配 LaTeX 中的 \boxed{...}（支持嵌套）
_BOXED_RE = re.compile(r"\\boxed\s*(\{.*\})", re.DOTALL)
# 匹配单个 $...$ 或 $$...$$
_DOLLAR_RE = re.compile(r"\${1,2}(.+?)\${1,2}", re.DOTALL)
# 最终答案的常见锚（the answer is / final answer / 因此 / 所以）
# 注意：不把单个 "=" 作为锚点，因为数学表达式里 "v'(x)=0" 这种很常见
_FINAL_ANS_RE = re.compile(
    r"(?:final answer|the answer is|therefore|thus|hence|所以|因此|答案是|结果是)\s*[:=]?\s*",
    re.IGNORECASE,
)


def _extract_balanced_braces(s: str, start: int) -> Optional[str]:
    """从s[start]（必须是'{'）起，提取平衡括号里的内容。"""
    if start >= len(s) or s[start] != "{":
        return None
    depth = 0
    i = start
    while i < len(s):
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
            if depth == 0:
                return s[start + 1 : i]
        i += 1
    return None


def extract_answer_from_text(text: str) -> str:
    """
    从模型生成的完整回答中提取最终答案。
    优先级：
      1. \boxed{...} （最后一个）
      2. "final answer / the answer is / 所以答案是" 后面的表达式
      3. 末尾的 $...$ 表达式
      4. 整个文本的最后一段
    """
    if not text:
        return ""
    text = text.strip()

    # 1. \boxed{...}（最后一个出现的优先）
    boxed_matches = list(_BOXED_RE.finditer(text))
    if boxed_matches:
        last = boxed_matches[-1]
        inner = _extract_balanced_braces(text, last.start(1))
        if inner is not None:
            return inner.strip()

    # 2. 最终答案锚点后面的内容
    # 找到最后一个锚点的位置
    last_anchor_end = 0
    for m in _FINAL_ANS_RE.finditer(text):
        last_anchor_end = m.end()
    if last_anchor_end > 0:
        after = text[last_anchor_end:].strip()
        # 优先取 \boxed{...}
        boxed_m = _BOXED_RE.search(after)
        if boxed_m:
            inner = _extract_balanced_braces(after, boxed_m.start(1))
            if inner:
                return inner.strip()
        # 取 $...$ 表达式（取最后一个，但如果是等式保留整体）
        dollar_ms = list(_DOLLAR_RE.finditer(after))
        if dollar_ms:
            cand = dollar_ms[-1].group(1).strip()
            # 如果是等式且等号左边是符号表达式（非纯数字），保留整体
            if "=" in cand:
                lhs = cand.split("=", 1)[0].strip()
                if not re.fullmatch(r"[-+]?[\d.]+", lhs):
                    return cand
                # 等号左边是数字（如 "=0"），取右边
                rhs = cand.split("=", 1)[1].strip()
                return rhs if rhs else cand
            return cand
        # 否则取第一行，截断到句末
        first_line = after.split("\n")[0].strip()
        first_line = re.split(r"[.!?。！？]\s*$", first_line)[0].strip()
        first_line = first_line.rstrip(".,;:。，；：")
        first_line = re.sub(r"^(?:is|=|:)\s*", "", first_line).strip()
        if first_line and len(first_line) < 200:
            return first_line.strip("$").strip()

    # 3. 末尾的 $...$ 表达式（最后一个）
    dollar_matches = list(_DOLLAR_RE.finditer(text))
    if dollar_matches:
        candidate = dollar_matches[-1].group(1).strip()
        if "=" in candidate:
            lhs = candidate.split("=", 1)[0].strip()
            if not re.fullmatch(r"[-+]?[\d.]+", lhs):
                return candidate  # 等式类，保留
            rhs = candidate.split("=", 1)[1].strip()
            return rhs if rhs else candidate
        return candidate

    # 4. 取最后一个非空行
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if lines:
        return lines[-1].strip("$").strip()

    return text.strip()


def normalize_answer(ans: str) -> str:
    r"""
    规范化答案字符串，为后续比较做准备。
      - 去掉前后空白和$
      - 统一 LaTeX 命令：\frac/\dfrac/\tfrac → frac 简写，\cdot → * 等
      - 去掉 \text{...} / \mathrm{...}
      - 统一空格
    """
    if ans is None:
        return ""
    s = str(ans).strip()
    s = s.strip("$").strip()
    s = re.sub(r"\\(?:dfrac|tfrac|cfrac|frac)", "frac", s)
    s = re.sub(r"\\(?:cdot|times|ast)", "*", s)
    s = re.sub(r"\\(?:div|divide)", "/", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", " ").replace("\\;", " ").replace("\\ ", " ")
    s = re.sub(r"\\(?:text|mathrm|mathbf|mathit)\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:operatorname)\s*\{([^}]*)\}", r"\1", s)
    s = re.sub(r"~+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    # 去掉外层 \boxed{} 残留
    if s.startswith("\\boxed{") and s.endswith("}"):
        inner = _extract_balanced_braces(s, 7)
        if inner is not None:
            s = inner
    # 统一等号/引号周围空白
    s = re.sub(r"\s*=\s*", " = ", s)
    s = re.sub(r"\s*'\s*", "'", s)
    s = re.sub(r"\s+", " ", s).strip()
    # 统一导数符号: v'(x)  v'(x)  v^{\prime}(x) -> v'(x)
    s = re.sub(r"(\w)\\prime\b", r"\1'", s)
    s = re.sub(r"(\w)^{\s*'\s*}", r"\1'", s)
    s = re.sub(r"(\w)''", r"\1''", s)  # 保持双撇
    return s


def compare_answers(pred: str, ref: str, verbose: bool = False) -> bool:
    """
    判断预测答案和参考答案是否等价。
    先做字符串规范化比较；失败再尝试 sympy 数学等价。
    """
    p = normalize_answer(pred)
    r = normalize_answer(ref)

    if not p or not r:
        return False

    # 字符串直接比较（小写，去掉空白）
    if p.replace(" ", "").lower() == r.replace(" ", "").lower():
        return True

    # 布尔/True/False/Yes/No
    bool_map = {
        "true": True, "false": False, "t": True, "f": False,
        "yes": True, "no": False,
    }
    p_low, r_low = p.lower(), r.lower()
    if p_low in bool_map and r_low in bool_map:
        return bool_map[p_low] == bool_map[r_low]
    # yes/no 等价 true/false
    yn_tf = {"yes": "true", "no": "false", "true": "yes", "false": "no"}
    if yn_tf.get(p_low) == r_low or yn_tf.get(r_low) == p_low:
        return True

    # 数值比较（整数/小数/分数）
    try:
        pn = _to_float(p)
        rn = _to_float(r)
        if pn is not None and rn is not None:
            # 浮点比较，相对误差 < 1e-3
            if abs(pn - rn) < 1e-3 * max(abs(rn), 1e-9):
                return True
            # 0 特殊处理
            if abs(rn) < 1e-9 and abs(pn) < 1e-6:
                return True
    except Exception:
        pass

    # 用 sympy 做表达式等价比较
    try:
        import sympy
        from sympy.parsing.latex import parse_latex

        p_expr = parse_latex(p)
        r_expr = parse_latex(r)
        diff = sympy.simplify(p_expr - r_expr)
        if diff == 0:
            return True
    except Exception:
        pass

    # 简化：去掉所有括号、空格、乘号再比
    p_clean = re.sub(r"[\s\(\)\[\]\{\}*·]", "", p).lower()
    r_clean = re.sub(r"[\s\(\)\[\]\{\}*·]", "", r).lower()
    if p_clean == r_clean:
        return True

    if verbose:
        print(f"    [compare] pred={p!r}  ref={r!r}")

    return False


def _to_float(s: str) -> Optional[float]:
    """尝试把字符串转float，能处理分数 a/b、\\frac{a}{b}、-、%、pi 等。"""
    if not s:
        return None
    s = s.strip()
    # LaTeX 分数 \frac{a}{b} 或 \dfrac{a}{b}（支持前面的负号，中间可能有空格）
    m = re.search(r"(-?)\s*(?:frac|dfrac|tfrac)\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}", s)
    if m:
        try:
            sign = -1.0 if m.group(1) == "-" else 1.0
            a_str, b_str = m.group(2), m.group(3)
            # 分子自带负号时也要考虑
            a = float(a_str)
            b = float(b_str)
            if b_str.startswith("-"):
                sign = -sign
                b = -b
            if abs(b) > 1e-12:
                return sign * a / b
        except (ValueError, ZeroDivisionError):
            pass
    # 简单 a/b
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", s.replace(" ", ""))
    if m:
        a, b = float(m.group(1)), float(m.group(2))
        if abs(b) > 1e-12:
            return a / b
    # π / pi
    if s.replace(" ", "").lower() in ("pi", r"\pi", "π"):
        import math
        return math.pi
    # 百分号
    if s.endswith("%"):
        try:
            return float(s[:-1].strip()) / 100.0
        except ValueError:
            return None
    # 普通数字（处理逗号千分位）
    s2 = s.replace(",", "").replace(" ", "")
    try:
        return float(s2)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 数据集
# ---------------------------------------------------------------------------


class MathDataset(Dataset):
    """DeepMath-103K 测试集，prompt 字段是 messages 格式。"""

    def __init__(self, parquet_path: str, tokenizer, max_samples: Optional[int] = None):
        self.tokenizer = tokenizer
        df = pd.read_parquet(parquet_path)
        if max_samples is not None:
            df = df.head(max_samples)
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        # prompt 字段是字符串化的 list，例如 "[{'role': 'user', 'content': '...'}]"
        raw_prompt = row["prompt"]
        if isinstance(raw_prompt, str):
            messages = json.loads(raw_prompt)
        else:
            messages = raw_prompt
        solution = str(row["solution"])
        # 提取参考答案（去掉外层 $...$）
        ref_answer = normalize_answer(solution)
        # 用 tokenizer 自带 chat template 格式化为文本
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        return {"idx": idx, "text": text, "ref": ref_answer, "solution": solution}


def collate_fn(batch: List[Dict[str, Any]], tokenizer) -> Dict[str, Any]:
    """左侧padding批处理。"""
    tokenized = tokenizer(
        [b["text"] for b in batch],
        padding="longest",
        return_tensors="pt",
        truncation=True,
        max_length=4096,
        add_special_tokens=False,
    )
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "idxs": [b["idx"] for b in batch],
        "refs": [b["ref"] for b in batch],
        "solutions": [b["solution"] for b in batch],
        "texts": [b["text"] for b in batch],
    }


# ---------------------------------------------------------------------------
# 主评估逻辑
# ---------------------------------------------------------------------------


def build_model(model_path: str):
    print(f"[load] tokenizer from {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, padding_side="left"
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|endoftext|>"

    print(f"[load] model from {model_path} (bf16)")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"[load] done in {time.time() - t0:.1f}s")
    return model, tokenizer


@torch.no_grad()
def generate_batch(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 0.0,
) -> List[str]:
    """批量生成，返回解码后的文本列表（含prompt部分，后面再切掉）。"""
    device = model.device
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.95

    outputs = model.generate(input_ids=input_ids, attention_mask=attention_mask, **gen_kwargs)
    # 切掉 prompt 部分
    new_tokens = outputs[:, input_ids.shape[1] :]
    texts = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
    return texts


def evaluate(args):
    model, tokenizer = build_model(args.model_path)

    print(f"[data] loading {args.data_path}")
    dataset = MathDataset(args.data_path, tokenizer, max_samples=args.max_samples)
    print(f"[data] {len(dataset)} samples")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, tokenizer),
        num_workers=2,
        pin_memory=True,
    )

    # 断点续跑：如果 output 文件已经存在，读取已有结果
    done_idxs = set()
    results_by_idx: Dict[int, Dict] = {}
    if args.resume and os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                done_idxs.add(r["idx"])
                results_by_idx[r["idx"]] = r
        print(f"[resume] found {len(done_idxs)} existing results")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)) or ".", exist_ok=True)
    # 先把已有的结果写回去
    out_f = open(args.output, "w", encoding="utf-8")
    for idx in sorted(results_by_idx.keys()):
        out_f.write(json.dumps(results_by_idx[idx], ensure_ascii=False) + "\n")
    out_f.flush()

    correct = 0
    total = 0
    t_start = time.time()
    n_new = 0

    for batch in tqdm(loader, desc="evaluating"):
        # 跳过已完成
        keep_mask = [i for i, idx in enumerate(batch["idxs"]) if idx not in done_idxs]
        if not keep_mask:
            # 整批已完成，仍然统计
            for idx in batch["idxs"]:
                if idx in results_by_idx and results_by_idx[idx].get("correct", False):
                    correct += 1
                total += 1
            continue

        idxs = [batch["idxs"][i] for i in keep_mask]
        input_ids = batch["input_ids"][keep_mask]
        attention_mask = batch["attention_mask"][keep_mask]
        refs = [batch["refs"][i] for i in keep_mask]

        try:
            preds_text = generate_batch(
                model,
                tokenizer,
                input_ids,
                attention_mask,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
        except Exception as e:
            print(f"\n[warn] generation failed on batch {idxs}: {e}")
            preds_text = [""] * len(idxs)

        for idx, pred_text, ref in zip(idxs, preds_text, refs):
            pred_ans = extract_answer_from_text(pred_text)
            ok = compare_answers(pred_ans, ref, verbose=args.verbose)
            rec = {
                "idx": idx,
                "pred_raw": pred_text,
                "pred_answer": pred_ans,
                "ref": ref,
                "correct": ok,
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done_idxs.add(idx)
            results_by_idx[idx] = rec
            correct += int(ok)
            total += 1
            n_new += 1

            if args.verbose and not ok:
                tqdm.write(f"[WRONG] idx={idx}")
                tqdm.write(f"  pred: {pred_ans[:200]}")
                tqdm.write(f"  ref : {ref[:200]}")
                tqdm.write("")

        out_f.flush()

        # 即时统计
        if total > 0:
            tqdm.write(
                f"  running acc: {correct}/{total} = {correct/total:.4f}"
                f"   (newly finished: {n_new})"
            )

    out_f.close()

    # 最终统计
    all_results = list(results_by_idx.values())
    final_correct = sum(1 for r in all_results if r.get("correct", False))
    final_total = len(all_results)
    acc = final_correct / final_total if final_total > 0 else 0.0
    elapsed = time.time() - t_start

    print("\n" + "=" * 60)
    print(f"Evaluation done.")
    print(f"  Model     : {args.model_path}")
    print(f"  Dataset   : {args.data_path}")
    print(f"  Samples   : {final_total}")
    print(f"  Correct   : {final_correct}")
    print(f"  Accuracy  : {acc:.4f}  ({final_correct}/{final_total})")
    print(f"  Time      : {elapsed:.1f}s  ({elapsed/max(n_new,1):.2f}s/sample for new)")
    print(f"  Results   : {args.output}")
    print("=" * 60)

    # 保存摘要
    summary_path = args.output + ".summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_path": args.model_path,
                "data_path": args.data_path,
                "samples": final_total,
                "correct": final_correct,
                "accuracy": acc,
                "elapsed_sec": elapsed,
                "max_new_tokens": args.max_new_tokens,
                "batch_size": args.batch_size,
                "temperature": args.temperature,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Summary saved to {summary_path}")

    return acc


def main():
    parser = argparse.ArgumentParser(description="DeepMath-103K evaluation")
    parser.add_argument(
        "--model_path",
        type=str,
        default="/home/chenxiang.101/workspace/checkpoints/Qwen3.5-4B",
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default="/home/chenxiang.101/workspace/datas/rl/DeepMath-103K/data/test-00000-of-00001.parquet",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="./outputs/eval_qwen3.5_4b_deepmath.jsonl",
        help="JSONL结果输出路径",
    )
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0, help="0=greedy")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="只评估前N题（快速调试用）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="断点续跑（默认开启）",
    )
    parser.add_argument(
        "--no_resume",
        action="store_false",
        dest="resume",
    )
    parser.add_argument("--verbose", action="store_true", help="打印错题详情")
    args = parser.parse_args()

    evaluate(args)


if __name__ == "__main__":
    main()
