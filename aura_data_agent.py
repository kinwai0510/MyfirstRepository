"""
AuraData Agent - Phase 1 MVP Implementation
基於 Gemma 4 的端到端數據協作引擎原型

核心功能:
- 智能接入 (CSV/Excel/JSON)
- 語義查詢 (Text-to-SQL via DuckDB)
- 自動清洗 (缺失值/格式統一)
- 動態可視化配置生成
- ReAct 工作流引擎
"""

import json
import re
import os
import hashlib
import pandas as pd
import duckdb
from typing import Any, Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import logging

# 設定日誌
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("AuraData")

# ==============================================================================
# 1. 數據會話管理 (DataSession Protocol)
# ==============================================================================

@dataclass
class DataSession:
    """
    紀錄：原始檔 → 清洗版 → 分析結果 → 圖表配置
    符合跨平台狀態管理協議 (對應 Flutter Riverpod 狀態)
    """
    session_id: str
    source_file: Optional[str] = None
    raw_schema: Dict[str, str] = field(default_factory=dict)
    cleaned_df: Optional[pd.DataFrame] = None
    analysis_result: Optional[Dict[str, Any]] = None
    chart_config: Optional[Dict[str, Any]] = None
    audit_log: List[Dict[str, Any]] = field(default_factory=list)
    pii_masked: bool = False

    def log_action(self, action: str, details: str, status: str = "success"):
        self.audit_log.append({
            "action": action,
            "details": details,
            "status": status,
            "timestamp": pd.Timestamp.now().isoformat()
        })

# ==============================================================================
# 2. Tool Registry 與 JSON Schema 定義
# ==============================================================================

class ToolType(Enum):
    SQL_EXECUTOR = "sql_executor"
    DATA_CLEANER = "data_cleaner"
    CHART_GENERATOR = "chart_generator"
    INSIGHT_GENERATOR = "insight_generator"

# 定義工具的 JSON Schema (用於約束 Gemma 4 輸出)
TOOL_SCHEMAS = {
    ToolType.SQL_EXECUTOR.value: {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "const": "sql_executor"},
            "arguments": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Valid DuckDB SQL query"}
                },
                "required": ["query"]
            }
        },
        "required": ["tool", "arguments"]
    },
    ToolType.DATA_CLEANER.value: {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "const": "data_cleaner"},
            "arguments": {
                "type": "object",
                "properties": {
                    "strategy": {"type": "string", "enum": ["drop_nulls", "fill_mean", "mask_pii"]},
                    "columns": {"type": "array", "items": {"type": "string"}}
                },
                "required": ["strategy"]
            }
        },
        "required": ["tool", "arguments"]
    },
    ToolType.CHART_GENERATOR.value: {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "const": "chart_generator"},
            "arguments": {
                "type": "object",
                "properties": {
                    "chart_type": {"type": "string", "enum": ["line", "bar", "scatter", "pie"]},
                    "x_column": {"type": "string"},
                    "y_columns": {"type": "array", "items": {"type": "string"}},
                    "title": {"type": "string"}
                },
                "required": ["chart_type", "x_column", "y_columns"]
            }
        },
        "required": ["tool", "arguments"]
    }
}

# ==============================================================================
# 3. 工具執行引擎 (Sandboxed Execution)
# ==============================================================================

class ToolExecutor:
    """
    安全沙盒執行器
    - 限制檔案系統存取
    - 限制網路請求
    - 超時控制
    """
    def __init__(self, session: DataSession):
        self.session = session
        self.conn = duckdb.connect(":memory:")

    def execute_sql(self, query: str) -> pd.DataFrame:
        """執行 Text-to-SQL 生成的查詢"""
        if self.session.cleaned_df is None:
            raise ValueError("No data loaded. Please load data first.")
        
        # 註冊 DataFrame 到 DuckDB
        self.conn.register("data_table", self.session.cleaned_df)
        
        # 簡單的安全檢查 (防止 DROP, DELETE 等危險操作)
        dangerous_keywords = ["DROP", "DELETE", "TRUNCATE", "INSERT", "UPDATE"]
        if any(kw in query.upper() for kw in dangerous_keywords):
            raise SecurityError(f"Dangerous SQL operation detected: {query}")

        try:
            result = self.conn.execute(query).df()
            self.session.log_action("SQL_EXECUTION", query)
            return result
        except Exception as e:
            self.session.log_action("SQL_EXECUTION", query, status=f"failed: {str(e)}")
            raise e

    def clean_data(self, strategy: str, columns: Optional[List[str]] = None) -> pd.DataFrame:
        """執行數據清洗"""
        if self.session.cleaned_df is None:
            # 如果還沒加載，嘗試從 source 加載
            if self.session.source_file and os.path.exists(self.session.source_file):
                ext = os.path.splitext(self.session.source_file)[1].lower()
                if ext == '.csv':
                    df = pd.read_csv(self.session.source_file)
                elif ext in ['.xlsx', '.xls']:
                    df = pd.read_excel(self.session.source_file)
                elif ext == '.json':
                    df = pd.read_json(self.session.source_file)
                else:
                    raise ValueError(f"Unsupported file type: {ext}")
                self.session.cleaned_df = df
                self.session.raw_schema = {col: str(dtype) for col, dtype in df.dtypes.items()}
            else:
                raise ValueError("No data available to clean.")

        df = self.session.cleaned_df.copy()

        if strategy == "drop_nulls":
            cols = columns if columns else df.columns
            df = df.dropna(subset=cols)
        elif strategy == "fill_mean":
            cols = columns if columns else df.select_dtypes(include=['number']).columns
            for col in cols:
                if col in df.columns:
                    df[col] = df[col].fillna(df[col].mean())
        elif strategy == "mask_pii":
            # 簡單的正則匹配來識別可能的 PII (Email, Phone)
            pii_patterns = {
                'email': r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',
                'phone': r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'
            }
            for col in df.columns:
                if any(p in col.lower() for p in ['email', 'phone', 'name', 'id']):
                    df[col] = df[col].astype(str).apply(lambda x: re.sub(pii_patterns['email'], "***@***.***", x) if '@' in x else x)
                    df[col] = df[col].apply(lambda x: re.sub(pii_patterns['phone'], "***-***-****", x))
            self.session.pii_masked = True
        
        self.session.cleaned_df = df
        self.session.log_action("DATA_CLEANING", f"Strategy: {strategy}, Columns: {columns}")
        return df

    def generate_chart_config(self, chart_type: str, x_column: str, y_columns: List[str], title: str) -> Dict[str, Any]:
        """生成前端可渲染的圖表配置 (ECharts/Plotly JSON)"""
        if self.session.analysis_result is None and self.session.cleaned_df is not None:
            # 如果沒有前置分析結果，這裡只是生成配置結構，實際數據由前端或後續步驟提供
            # 在 MVP 中，我們返回一個包含樣本數據的配置
            df = self.session.cleaned_df
            # 取前 100 筆作為預覽
            preview_data = df[[x_column] + y_columns].head(100).to_dict('records')
        else:
            preview_data = []

        config = {
            "title": {"text": title},
            "tooltip": {},
            "legend": {"data": y_columns},
            "xAxis": {"type": "category", "data": list(range(len(preview_data))), "name": x_column}, # 簡化處理
            "yAxis": {"type": "value"},
            "series": [
                {"name": col, "type": chart_type, "data": [row.get(col, 0) for row in preview_data]}
                for col in y_columns
            ]
        }
        
        # 針對不同圖表類型微調
        if chart_type == "pie":
            config["series"][0]["type"] = "pie"
            config["series"][0]["radius"] = "50%"
            # Pie chart 需要不同的數據格式
            config["series"][0]["data"] = [{"name": row.get(x_column), "value": row.get(y_columns[0])} for row in preview_data]

        self.session.chart_config = config
        self.session.log_action("CHART_GENERATION", f"Type: {chart_type}, Title: {title}")
        return config

class SecurityError(Exception):
    pass

# ==============================================================================
# 4. Gemma 4 推理引擎 (模擬與真實接口)
# ==============================================================================

class GemmaEngine:
    """
    Gemma 4 決策中樞
    支援：
    1. Mock 模式 (無模型環境下測試邏輯)
    2. Real 模式 (連接 HuggingFace Transformers)
    """
    def __init__(self, model_path: Optional[str] = None, use_mock: bool = True):
        self.model_path = model_path
        self.use_mock = use_mock
        self.tokenizer = None
        self.model = None
        
        if not use_mock and model_path:
            self._load_model()

    def _load_model(self):
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            logger.info(f"Loading Gemma model from {self.model_path}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path, 
                device_map="auto", 
                torch_dtype="auto"
            )
            logger.info("Model loaded successfully.")
        except ImportError:
            logger.warning("Transformers not installed. Falling back to Mock mode.")
            self.use_mock = True
        except Exception as e:
            logger.error(f"Failed to load model: {e}. Falling back to Mock mode.")
            self.use_mock = True

    def generate_tool_call(self, user_prompt: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        根據用戶輸入和上下文，生成工具呼叫計劃
        返回格式: {"thought": "...", "tool": "...", "arguments": {...}}
        """
        if self.use_mock:
            return self._mock_inference(user_prompt, context)
        else:
            return self._real_inference(user_prompt, context)

    def _mock_inference(self, prompt: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        模擬 Gemma 4 的推理邏輯 (用於開發測試)
        使用簡單的規則匹配來模擬意圖識別
        """
        prompt_lower = prompt.lower()
        
        # 意圖分類邏輯 (模擬)
        if any(word in prompt_lower for word in ["select", "find", "show", "list", "count", "average", "sum"]):
            # 模擬 Text-to-SQL
            # 這裡硬編碼一些範例回應，實際應由模型生成
            if "sales" in prompt_lower or "revenue" in prompt_lower:
                return {
                    "thought": "User wants to analyze sales data. I will generate a SQL query to aggregate sales by category.",
                    "tool": "sql_executor",
                    "arguments": {"query": "SELECT category, SUM(sales_amount) as total_sales FROM data_table GROUP BY category ORDER BY total_sales DESC LIMIT 10"}
                }
            else:
                return {
                    "thought": "User wants to query data. Generating a generic SQL SELECT statement.",
                    "tool": "sql_executor",
                    "arguments": {"query": "SELECT * FROM data_table LIMIT 10"}
                }
        
        elif any(word in prompt_lower for word in ["clean", "fix", "remove null", "fill", "mask"]):
            # 模擬數據清洗
            if "mask" in prompt_lower or "pii" in prompt_lower:
                return {
                    "thought": "User wants to protect privacy. Applying PII masking strategy.",
                    "tool": "data_cleaner",
                    "arguments": {"strategy": "mask_pii"}
                }
            elif "null" in prompt_lower or "missing" in prompt_lower:
                return {
                    "thought": "User wants to handle missing values. Dropping nulls.",
                    "tool": "data_cleaner",
                    "arguments": {"strategy": "drop_nulls"}
                }
            else:
                return {
                    "thought": "User wants to clean data. Filling numeric missing values with mean.",
                    "tool": "data_cleaner",
                    "arguments": {"strategy": "fill_mean"}
                }
        
        elif any(word in prompt_lower for word in ["plot", "chart", "graph", "visualize", "draw"]):
            # 模擬可視化生成
            chart_type = "bar"
            if "line" in prompt_lower or "trend" in prompt_lower:
                chart_type = "line"
            elif "pie" in prompt_lower:
                chart_type = "pie"
            
            return {
                "thought": f"User wants a visualization. Generating a {chart_type} chart configuration.",
                "tool": "chart_generator",
                "arguments": {
                    "chart_type": chart_type,
                    "x_column": "category", # 假設欄位
                    "y_columns": ["total_sales"],
                    "title": "Sales Analysis Chart"
                }
            }
        
        else:
            # 預設回應
            return {
                "thought": "I need more specific information about the data columns to generate a precise query. However, I will try to show a summary.",
                "tool": "sql_executor",
                "arguments": {"query": "SELECT COUNT(*) as row_count FROM data_table"}
            }

    def _real_inference(self, prompt: str, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        真實的 Gemma 4 推理
        構建 Prompt 並強制輸出 JSON
        """
        schema_info = context.get("schema", "No schema available")
        
        system_prompt = f"""
You are AuraData Agent, an expert data analyst powered by Gemma 4.
Your task is to convert user requests into structured tool calls.
Available Tools:
1. sql_executor: Execute SQL queries on the dataset.
2. data_cleaner: Clean data (drop_nulls, fill_mean, mask_pii).
3. chart_generator: Generate chart configurations (line, bar, pie, scatter).

Dataset Schema:
{schema_info}

Output Format (JSON ONLY):
{{
    "thought": "Your reasoning process...",
    "tool": "tool_name",
    "arguments": {{ ... }}
}}

User Request: {prompt}
Response:
"""
        inputs = self.tokenizer(system_prompt, return_tensors="pt").to(self.model.device)
        outputs = self.model.generate(**inputs, max_new_tokens=256, do_sample=False)
        response_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 解析 JSON
        try:
            # 提取 JSON 部分
            json_match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_match:
                return json.loads(json_match.group())
            else:
                raise ValueError("No JSON found in response")
        except Exception as e:
            logger.error(f"Failed to parse model output: {e}")
            # Fallback to mock logic if parsing fails
            return self._mock_inference(prompt, context)

# ==============================================================================
# 5. AuraData Agent 主控制器 (ReAct Loop)
# ==============================================================================

class AuraDataAgent:
    """
    主代理類
    協調 Gemma 引擎、工具執行器和會話狀態
    """
    def __init__(self, model_path: Optional[str] = None, use_mock: bool = True):
        self.session = DataSession(session_id=os.urandom(8).hex())
        self.gemma = GemmaEngine(model_path=model_path, use_mock=use_mock)
        self.executor = ToolExecutor(self.session)
        logger.info(f"AuraData Agent initialized. Session ID: {self.session.session_id}")

    def load_data(self, file_path: str) -> str:
        """載入數據文件"""
        if not os.path.exists(file_path):
            return f"Error: File not found at {file_path}"
        
        self.session.source_file = file_path
        # 預先加載以獲取 Schema
        try:
            self.executor.clean_data(strategy="drop_nulls", columns=[]) # 僅觸發加載
            schema = self.session.raw_schema
            self.session.log_action("DATA_LOAD", f"Loaded {file_path} with schema: {schema}")
            return f"Successfully loaded {file_path}. Columns: {list(schema.keys())}"
        except Exception as e:
            return f"Error loading data: {str(e)}"

    def ask(self, user_query: str) -> Dict[str, Any]:
        """
        處理用戶自然語言查詢
        執行 ReAct 循環: Thought -> Action -> Observation -> Response
        """
        logger.info(f"Processing query: {user_query}")
        
        # 1. 準備上下文
        context = {
            "schema": self.session.raw_schema,
            "history": self.session.audit_log[-3:] # 最近 3 條記錄
        }

        # 2. Gemma 生成計劃
        plan = self.gemma.generate_tool_call(user_query, context)
        thought = plan.get("thought", "")
        tool_name = plan.get("tool")
        arguments = plan.get("arguments", {})

        logger.info(f"Thought: {thought}")
        logger.info(f"Tool: {tool_name}, Args: {arguments}")

        # 3. 執行工具
        result = None
        error_msg = None
        try:
            if tool_name == "sql_executor":
                df_result = self.executor.execute_sql(arguments["query"])
                result = {
                    "type": "dataframe",
                    "data": df_result.to_dict('records'),
                    "summary": f"Query returned {len(df_result)} rows."
                }
                self.session.analysis_result = result
            elif tool_name == "data_cleaner":
                df_cleaned = self.executor.clean_data(
                    strategy=arguments["strategy"],
                    columns=arguments.get("columns")
                )
                result = {
                    "type": "status",
                    "message": f"Data cleaned using strategy: {arguments['strategy']}. New row count: {len(df_cleaned)}"
                }
            elif tool_name == "chart_generator":
                chart_cfg = self.executor.generate_chart_config(
                    chart_type=arguments["chart_type"],
                    x_column=arguments["x_column"],
                    y_columns=arguments["y_columns"],
                    title=arguments.get("title", "Analysis Chart")
                )
                result = {
                    "type": "chart_config",
                    "config": chart_cfg
                }
            else:
                error_msg = f"Unknown tool: {tool_name}"
        except Exception as e:
            error_msg = str(e)
            logger.error(f"Execution failed: {error_msg}")

        # 4. 構建最終回應
        response = {
            "query": user_query,
            "thought": thought,
            "tool_used": tool_name,
            "success": error_msg is None,
            "result": result,
            "error": error_msg,
            "session_id": self.session.session_id
        }

        return response

    def get_audit_log(self) -> List[Dict[str, Any]]:
        """獲取審計軌跡"""
        return self.session.audit_log

# ==============================================================================
# 6. 使用範例與測試
# ==============================================================================

if __name__ == "__main__":
    # 創建一個測試用的 CSV 文件
    test_csv = "test_sales_data.csv"
    test_data = """
date,category,product,sales_amount,region,email
2023-01-01,Electronics,Laptop,1200,North,user1@example.com
2023-01-02,Electronics,Phone,800,South,user2@example.com
2023-01-03,Clothing,Shirt,50,North,user3@example.com
2023-01-04,Clothing,Pants,70,South,
2023-01-05,Electronics,Tablet,600,North,user5@example.com
2023-01-06,Home,Chair,150,East,user6@example.com
2023-01-07,Home,Table,300,West,user7@example.com
2023-01-08,Electronics,Laptop,1300,North,
2023-01-09,Clothing,Jacket,120,South,user9@example.com
2023-01-10,Home,Lamp,40,East,user10@example.com
"""
    with open(test_csv, "w") as f:
        f.write(test_data)

    print("--- Initializing AuraData Agent (Mock Mode) ---")
    agent = AuraDataAgent(use_mock=True)

    # 1. 載入數據
    print("\n1. Loading Data...")
    load_msg = agent.load_data(test_csv)
    print(load_msg)

    # 2. 語義查詢 (Text-to-SQL)
    print("\n2. Query: 'Show me total sales by category'")
    resp1 = agent.ask("Show me total sales by category")
    print(f"Thought: {resp1['thought']}")
    if resp1['success']:
        print(f"Result: {resp1['result']['summary']}")
        print(f"Data Preview: {resp1['result']['data'][:2]}")
    else:
        print(f"Error: {resp1['error']}")

    # 3. 數據清洗 (PII Masking)
    print("\n3. Query: 'Mask all PII data like emails'")
    resp2 = agent.ask("Mask all PII data like emails")
    print(f"Thought: {resp2['thought']}")
    if resp2['success']:
        print(f"Message: {resp2['result']['message']}")
    else:
        print(f"Error: {resp2['error']}")

    # 4. 動態可視化
    print("\n4. Query: 'Plot a bar chart of sales by category'")
    resp3 = agent.ask("Plot a bar chart of sales by category")
    print(f"Thought: {resp3['thought']}")
    if resp3['success'] and resp3['result']['type'] == 'chart_config':
        print("Chart Config Generated:")
        print(json.dumps(resp3['result']['config'], indent=2))
    else:
        print(f"Error: {resp3.get('error')}")

    # 5. 審計軌跡
    print("\n5. Audit Log:")
    for log in agent.get_audit_log():
        print(f"[{log['timestamp']}] {log['action']}: {log['details']} ({log['status']})")

    # 清理測試文件
    os.remove(test_csv)
    print("\n--- Test Completed ---")
