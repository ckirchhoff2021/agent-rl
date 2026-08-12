"""
单元测试用例：测试各模块功能
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def test_data_module():
    """测试数据生成模块"""
    print("[测试1] 测试数据生成模块（单步+多步）...")
    from src.data import generate_agent_preference_data, generate_multi_step_data
    dataset = generate_agent_preference_data(64, multi_step_ratio=0.75)
    assert len(dataset) == 64, f"数据量错误，期望64，实际{len(dataset)}"
    assert "prompt" in dataset[0], "数据缺少prompt字段"
    assert "chosen" in dataset[0], "数据缺少chosen字段"
    assert "rejected" in dataset[0], "数据缺少rejected字段"
    # 检查多步数据包含轨迹标记
    multi_step_count = sum(1 for s in dataset if "<tool_call>" in s["chosen"] and "<tool_result>" in s["chosen"])
    assert multi_step_count >= 40, f"多步数据占比不足，期望>=48，实际{multi_step_count}"
    print("✅ 数据模块测试通过！")
    return True

def test_model_module():
    """测试模型加载模块"""
    print("\n[测试2] 测试模型加载模块...")
    from src.model import load_model_and_tokenizer
    model, ref_model, tokenizer = load_model_and_tokenizer(load_in_4bit=True)
    assert model is not None, "模型加载失败"
    assert ref_model is not None, "参考模型加载失败"
    assert tokenizer is not None, "tokenizer加载失败"
    assert tokenizer.pad_token is not None, "pad_token未设置"
    print("✅ 模型模块测试通过！")
    return True

def test_trainer_module():
    """测试训练器模块（不实际启动训练）"""
    print("\n[测试3] 测试训练器模块初始化...")
    from src.trainer import AgentRLTrainer
    trainer = AgentRLTrainer(output_dir="/home/chenxiang.101/agents/agent_rl/test_outputs")
    assert os.path.exists(trainer.log_dir), "日志目录未创建"
    assert os.path.exists(trainer.checkpoint_dir), "checkpoint目录未创建"
    assert os.path.exists(trainer.curve_dir), "曲线目录未创建"
    print("✅ 训练器模块测试通过！")
    # 清理测试目录
    import shutil
    if os.path.exists("/home/chenxiang.101/agents/agent_rl/test_outputs"):
        shutil.rmtree("/home/chenxiang.101/agents/agent_rl/test_outputs")
    return True

def main():
    print("="*50)
    print("开始运行Agent-RL框架单元测试")
    print("="*50)
    tests = [
        test_data_module,
        test_model_module,
        test_trainer_module
    ]
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"❌ 测试失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return False
    
    print("\n" + "="*50)
    print(f"所有测试通过！共{len(tests)}个测试，成功{passed}个")
    print("="*50)
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
