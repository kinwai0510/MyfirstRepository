# Gemma DataAgent

基於 Google Gemma 模型的數據分析智能代理 (Data Analysis Agent based on Google Gemma Model)

## 功能特點 (Features)

- 🤖 **Gemma 模型驅動**: 使用 Google 的 Gemma 大型語言模型進行自然語言理解
- 📊 **多格式數據支持**: 支持 CSV、Excel、JSON、Parquet、Feather、SQL 等多種數據格式
- 💬 **自然語言查詢**: 用自然語言提問，獲取數據洞察
- 🔍 **自動數據分析**: 自動執行綜合數據分析
- 💻 **代碼生成**: 生成 pandas 代碼完成特定任務
- 📝 **對話歷史**: 保存和加載對話歷史
- 🎯 **上下文感知**: 理解對話上下文，提供連貫的回答

## 安裝依賴 (Installation)

```bash
pip install transformers torch accelerate pandas pathlib
```

## 快速開始 (Quick Start)

### 基本用法 (Basic Usage)

```python
from data_agent import GemmaDataAgent, create_agent
import pandas as pd

# 創建代理 (Create agent)
agent = create_agent(model_name="google/gemma-2-9b-it", use_gpu=True)

# 加載數據 (Load data)
# 從文件加載
df = agent.load_data("your_data.csv", data_name="my_dataset")

# 或直接從 DataFrame 加載
sample_data = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie'],
    'age': [25, 30, 35],
    'city': ['NYC', 'LA', 'Chicago']
})
agent.load_dataframe(sample_data, "employees")

# 提問 (Ask questions)
response = agent.ask("Can you summarize this dataset?")
print(response)

# 數據分析 (Data analysis)
analysis = agent.analyze("comprehensive")
print(analysis)

# 生成代碼 (Generate code)
code = agent.generate_code("Group by city and calculate average age")
print(code)
```

### 交互式模式 (Interactive Mode)

```python
# 運行交互會話
while True:
    user_input = input("\nYou: ")
    if user_input.lower() in ['quit', 'exit', 'q']:
        break
    response = agent.ask(user_input)
    print(f"\nAgent: {response}")
```

## API 參考 (API Reference)

### 類 (Class): `GemmaDataAgent`

#### 初始化參數 (Initialization Parameters)

- `model_name`: HuggingFace 模型名稱 (默認："google/gemma-2-9b-it")
- `max_tokens`: 最大生成 token 數 (默認：1024)
- `temperature`: 採樣溫度 (默認：0.7)
- `use_gpu`: 是否使用 GPU (默認：True)

#### 主要方法 (Main Methods)

##### `load_data(data_path, data_name=None, **kwargs)`
從文件加載數據
- 支持格式：CSV, Excel, JSON, Parquet, Feather, SQL

##### `load_dataframe(df, data_name="custom_data")`
從 pandas DataFrame 加載數據

##### `ask(question)`
詢問關於數據的問題
- 返回：自然語言回答

##### `analyze(task="comprehensive")`
執行自動化數據分析
- 任務類型：'comprehensive', 'quick', 'statistical', 'categorical'

##### `generate_code(task)`
生成完成特定任務的 pandas 代碼

##### `chat(message)`
繼續對話（與 ask 相同）

##### `reset()`
重置對話歷史

##### `save_conversation(filepath)`
保存對話歷史到文件

##### `load_conversation(filepath)`
從文件加載對話歷史

## 示例問題 (Example Questions)

- "What is the average salary?"
- "Show me employees in NYC"
- "Analyze the data for patterns"
- "Generate code to group by department"
- "What columns are available?"
- "Are there any missing values?"
- "Export this data to CSV"

## 注意事項 (Notes)

1. **模型訪問**: Gemma 模型需要 HuggingFace 賬戶並獲得訪問權限
   - 訪問 https://huggingface.co/google/gemma-2-9b-it 申請訪問
   - 或使用 `huggingface-cli login` 登錄

2. **GPU 加速**: 建議使用 GPU 以獲得更好的性能
   - 需要安裝 CUDA 和相應的 PyTorch 版本

3. **Mock 模式**: 如果無法加載模型，代理會在 mock 模式下運行
   - 提供基本的數據信息和指導
   - 適合開發和測試

## 替代模型 (Alternative Models)

如果無法訪問 Gemma，可以考慮以下替代方案：

```python
# 使用其他開源模型
agent = create_agent(model_name="mistralai/Mistral-7B-Instruct-v0.3")
agent = create_agent(model_name="meta-llama/Llama-2-7b-chat-hf")
agent = create_agent(model_name="Qwen/Qwen2.5-7B-Instruct")
```

## 授權 (License)

MIT License

## 貢獻 (Contributing)

歡迎提交 Issue 和 Pull Request！
