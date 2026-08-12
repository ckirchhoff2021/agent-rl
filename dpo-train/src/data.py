"""
DPO/Agent-RL数据生成模块：支持单步工具调用、多步标准多轮对话轨迹数据生成
格式符合Qwen3.5原生对话格式，角色区分：user(用户任务/指令)/assistant(模型思考+工具调用+回答)/tool(工具返回结果)
"""
import random
from datasets import Dataset

# ---------------------- 单步工具数据（标准对话格式） ----------------------
def generate_single_step_data(num_samples: int = 64) -> list:
    """生成单步工具调用偏好对（对话格式）"""
    tools = [
        {
            "name": "calculator",
            "correct_calls": [
                "calculator(\"1+1\")", "calculator(\"(12+34)*5/2\")", "calculator(\"sqrt(16)\")", "calculator(\"2**10\")"
            ],
            "wrong_calls": [
                "calculator(1+1)", "calculator(\"天气怎么样\")", "calculator()", "unknown_tool(\"1+1\")"
            ],
            "tool_returns": ["2", "115", "4.0", "1024"]
        },
        {
            "name": "web_search",
            "correct_calls": [
                "web_search(\"2026年AI行业最新进展\")", "web_search(\"北京今日天气\")", "web_search(\"Qwen3.5模型参数\")"
            ],
            "wrong_calls": [
                "web_search(123)", "web_search()", "calculator(\"2026年AI进展\")", "web_search(\"1+1等于几\")"
            ],
            "tool_returns": ["2026年AI行业最新进展包含多模态模型突破", "北京今日晴，25℃", "Qwen3.5-0.8B参数约8亿"]
        },
        {
            "name": "file_reader",
            "correct_calls": [
                "file_reader(\"/home/user/test.py\")", "file_reader(\"./data.json\")", "file_reader(\"README.md\")"
            ],
            "wrong_calls": [
                "file_reader(/home/user/test.py)", "file_reader()", "web_search(\"./test.py\")", "file_reader(123)"
            ],
            "tool_returns": ["print('hello world')", "{\"key\": \"value\"}", "# 项目说明文档"]
        },
        {
            "name": "terminal",
            "correct_calls": [
                "terminal(\"ls -la\")", "terminal(\"python train.py\")", "terminal(\"pip install torch\")"
            ],
            "wrong_calls": [
                "terminal(ls -la)", "terminal()", "file_reader(\"ls -la\")", "terminal(123)"
            ],
            "tool_returns": ["total 20K\ntrain.py\nREADME.md", "训练完成，loss=0.1", "Successfully installed torch-2.10.0"]
        }
    ]
    
    data = []
    for _ in range(num_samples):
        idx = random.randint(0, len(tools)-1)
        tool = tools[idx]
        correct_call = random.choice(tool["correct_calls"])
        tool_ret = random.choice(tool["tool_returns"])
        wrong_call = random.choice(tool["wrong_calls"])
        
        prompt = [{"role": "user", "content": f"请调用合适的工具完成以下任务：{tool['name']}相关任务"}]
        # 正确轨迹：调用工具→得到结果→返回回答
        chosen = [
            {"role": "assistant", "content": f"\n"},
            {"role": "tool", "content": tool_ret},
            {"role": "assistant", "content": f"<final>{tool_ret}</final>"}
        ]
        # 错误轨迹：错误调用
        rejected = [
            {"role": "assistant", "content": f"\n"}
        ]
        data.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    
    # 普通问答
    qa_pairs = [
        {"q": "1+1等于几？", "a": "2", "w": "3"},
        {"q": "中国首都是哪里？", "a": "北京", "w": "上海"},
        {"q": "一年有多少个月？", "a": "12", "w": "10"},
        {"q": "水的沸点是多少摄氏度？", "a": "100", "w": "0"},
    ] * 8
    for qa in qa_pairs[:num_samples//4]:
        data.append({
            "prompt": [{"role": "user", "content": qa["q"]}],
            "chosen": [{"role": "assistant", "content": qa["a"]}],
            "rejected": [{"role": "assistant", "content": qa["w"]}]
        })
    return data

# ---------------------- 多步轨迹数据（标准多轮对话格式，角色区分） ----------------------
def generate_multi_step_data(num_samples: int = 192) -> list:
    """生成多步Agent任务偏好对，标准多轮对话格式，自动区分assistant/tool角色"""
    data = []
    
    # ==================== 场景1：代码任务（写代码→运行报错→修复→成功） ====================
    code_tasks = [
        {
            "prompt": [{"role": "user", "content": "写一个Python脚本计算1到100的和，保存为sum.py并运行，输出结果"}],
            "chosen": [
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "文件写入成功"},
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "5050"},
                {"role": "assistant", "content": "<final>1到100的和是5050，代码保存为sum.py，运行结果正确</final>"}
            ],
            "rejected_options": [
                # 错误1：第一步选错工具
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "101"},
                    {"role": "assistant", "content": "<final>1到100的和是101</final>"}
                ],
                # 错误2：代码写错，报错不修复
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "文件写入成功"},
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "SyntaxError: Missing parentheses in call to 'print'"},
                    {"role": "assistant", "content": "<final>运行失败，报错SyntaxError</final>"}
                ],
                # 错误3：幻觉调用不存在的工具
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "工具不存在"},
                    {"role": "assistant", "content": "<final>无法完成任务</final>"}
                ]
            ]
        },
        {
            "prompt": [{"role": "user", "content": "安装requests库，然后写一个脚本访问百度首页并打印状态码，运行测试"}],
            "chosen": [
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "Successfully installed requests-2.32.0"},
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "文件写入成功"},
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "200"},
                {"role": "assistant", "content": "<final>requests安装成功，脚本运行返回200，访问正常</final>"}
            ],
            "rejected_options": [
                # 错误1：没装库直接写代码，导入报错不处理
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "文件写入成功"},
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "ModuleNotFoundError: No module named 'requests'"},
                    {"role": "assistant", "content": "<final>运行报错，没有requests模块</final>"}
                ],
                # 错误2：安装命令写错
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "ERROR: Could not find a version that satisfies the requirement request"},
                    {"role": "assistant", "content": "<final>安装requests失败</final>"}
                ]
            ]
        }
    ]
    
    # ==================== 场景2：信息搜索任务（搜索→读内容→总结） ====================
    search_tasks = [
        {
            "prompt": [{"role": "user", "content": "搜索2026年北京AI大会的举办时间和地点，总结结果"}],
            "chosen": [
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "2026世界人工智能大会北京峰会将于2026年9月15日-17日在北京国家会议中心举办，主题为AI赋能实体经济。"},
                {"role": "assistant", "content": "<final>2026年北京AI大会（世界人工智能大会北京峰会）举办时间：2026年9月15日-17日，地点：北京国家会议中心，主题：AI赋能实体经济。</final>"}
            ],
            "rejected_options": [
                # 错误1：搜索关键词太宽找不到结果，直接放弃
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "搜索结果包含多个AI大会，无明确2026北京信息"},
                    {"role": "assistant", "content": "<final>找不到2026北京AI大会的信息</final>"}
                ],
                # 错误2：第一步选错工具用计算器
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "计算错误"},
                    {"role": "assistant", "content": "<final>无法查询到结果</final>"}
                ],
                # 错误3：搜索到结果胡乱总结
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "2026世界人工智能大会北京峰会将于2026年9月15日-17日在北京国家会议中心举办"},
                    {"role": "assistant", "content": "<final>2026北京AI大会将于2026年10月在上海举办。</final>"}
                ]
            ]
        }
    ]
    
    # ==================== 场景3：文件操作任务（列目录→读文件→处理→保存） ====================
    file_tasks = [
        {
            "prompt": [{"role": "user", "content": "查看当前目录下的data.txt文件，读取内容，统计字数，把结果写入count.txt"}],
            "chosen": [
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "data.txt  README.md  train.py"},
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "这是测试文件内容，用于多步Agent训练测试，总共有三十个汉字。"},
                {"role": "assistant", "content": "\n"},
                {"role": "tool", "content": "文件写入成功"},
                {"role": "assistant", "content": "<final>完成统计，data.txt共30字，结果已保存到count.txt</final>"}
            ],
            "rejected_options": [
                # 错误1：不先确认文件存在，直接读不存在的文件
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "FileNotFoundError: No such file or directory"},
                    {"role": "assistant", "content": "<final>文件不存在，无法完成统计</final>"}
                ],
                # 错误2：读了内容但统计错误
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "data.txt  README.md  train.py"},
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "这是测试文件内容，用于多步Agent训练测试，总共有三十个汉字。"},
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "文件写入成功"},
                    {"role": "assistant", "content": "<final>统计完成，共20字，保存到count.txt</final>"}
                ],
                # 错误3：选错工具用搜索查本地文件
                [
                    {"role": "assistant", "content": "\n"},
                    {"role": "tool", "content": "无相关结果"},
                    {"role": "assistant", "content": "<final>找不到data.txt文件内容</final>"}
                ]
            ]
        }
    ]
    
    # 采样生成数据
    all_tasks = code_tasks + search_tasks + file_tasks
    for _ in range(num_samples):
        task = random.choice(all_tasks)
        rejected = random.choice(task["rejected_options"])
        data.append({
            "prompt": task["prompt"],
            "chosen": task["chosen"],
            "rejected": rejected
        })
    
    return data

# ---------------------- 总数据集生成入口 ----------------------
def generate_agent_preference_data(num_samples: int = 256, multi_step_ratio: float = 0.75) -> Dataset:
    """
    生成Agent偏好数据集（标准多轮对话格式）
    :param num_samples: 总样本量
    :param multi_step_ratio: 多步轨迹样本占比，默认75%多步，25%单步
    """
    multi_step_num = int(num_samples * multi_step_ratio)
    single_step_num = num_samples - multi_step_num
    
    data = []
    data.extend(generate_multi_step_data(multi_step_num))
    data.extend(generate_single_step_data(single_step_num))
    
    random.shuffle(data)
    data = data[:num_samples]
    return Dataset.from_list(data)

if __name__ == "__main__":
    dataset = generate_agent_preference_data(32)
    print(f"生成数据集大小: {len(dataset)}")
    print(f"样例prompt: {dataset[0]['prompt']}")
    print(f"\n样例chosen轨迹:\n{dataset[0]['chosen']}")
    print(f"\n样例rejected轨迹:\n{dataset[0]['rejected']}")
