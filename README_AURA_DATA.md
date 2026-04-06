# AuraData Agent

**基於 Gemma 4 的端到端數據協作引擎原型 (Phase 1 MVP)**

AuraData Agent 是一個以 Gemma 4 為決策中樞的智能數據分析模組，支援自然語言驅動的資料接入、清洗、查詢、分析與可視化。設計遵循 Local-First 原則，預設離線執行，具備企業級合規與審計軌跡功能。

## 📊 核心能力

| 能力層 | 功能說明 | Gemma 4 技術映射 |
|--------|---------|-----------------|
| 📥 **智能接入** | 自動解析 CSV/Excel/JSON，自動識別 Schema | 多模態表格理解 + 結構化輸出約束 |
| 🔍 **語義查詢** | Text-to-SQL (DuckDB)，自然語言篩選與分組 | Tool Calling + 程式碼生成優化 |
| 🧹 **自動清洗** | 缺失值處理、PII 脫敏、欄位對齊 | 規則推理 + 上下文感知 |
| 🖼️ **動態可視化** | 生成 ECharts/Plotly 配置 JSON | JSON Schema 強制輸出 |
| 🤖 **ReAct 工作流** | 意圖識別 → 計劃生成 → 工具執行 → 結果驗證 | ReAct 架構 + 狀態機管理 |

## 🏗️ 架構設計

```
┌─────────────────────────────────────────────────────────────┐
│                    Flutter Frontend (UI)                    │
│            (flutter_isolate + fl_chart / Syncfusion)        │
└─────────────────────────────────────────────────────────────┘
                              ↕ (JSON Protocol)
┌─────────────────────────────────────────────────────────────┐
│                  AuraData Agent (Python Core)               │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ GemmaEngine  │  │ToolExecutor  │  │ DataSession  │      │
│  │ (Gemma 4 LLM)│  │ (DuckDB/Pandas)│ │ (State Mgmt) │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│         ↕                 ↕                  ↕              │
│  ┌─────────────────────────────────────────────────────┐   │
│  │              Tool Registry (JSON Schema)            │   │
│  │  - sql_executor   - data_cleaner   - chart_gen     │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              ↕
┌─────────────────────────────────────────────────────────────┐
│              Local Data Layer (DuckDB-WASM / Native)        │
│         CSV / Parquet / SQLite / REST API Connectors        │
└─────────────────────────────────────────────────────────────┘
```

## 🚀 快速開始

### 安裝依賴

```bash
pip install pandas duckdb
# 如需真實模型推理（需 HuggingFace 權限）
# pip install transformers torch accelerate
```

### 基本使用

```python
from aura_data_agent import AuraDataAgent

# 初始化 Agent (預設 Mock 模式)
agent = AuraDataAgent(use_mock=True)

# 1. 載入數據
load_msg = agent.load_data("sales_data.csv")
print(load_msg)
# > Successfully loaded sales_data.csv. Columns: ['date', 'category', 'sales', ...]

# 2. 語義查詢 (Text-to-SQL)
response = agent.ask("Show me total sales by category")
if response['success']:
    print(response['result']['data'])
    # > [{'category': 'Electronics', 'total_sales': 2600}, ...]

# 3. 數據清洗 (PII 脫敏)
clean_resp = agent.ask("Mask all PII data like emails and phones")
print(clean_resp['result']['message'])
# > Data cleaned using strategy: mask_pii. New row count: 150

# 4. 動態可視化
chart_resp = agent.ask("Plot a line chart of sales trend over time")
if chart_resp['success']:
    chart_config = chart_resp['result']['config']
    # 將 chart_config 傳遞給前端 ECharts/Plotly 渲染
    print(json.dumps(chart_config, indent=2))

# 5. 查看審計軌跡 (符合 GDPR/CCPA)
audit_logs = agent.get_audit_log()
for log in audit_logs:
    print(f"[{log['timestamp']}] {log['action']}: {log['details']}")
```

## 🔑 核心組件說明

### 1. DataSession (狀態管理協議)

記錄完整數據處理流程：`原始檔 → 清洗版 → 分析結果 → 圖表配置`

```python
@dataclass
class DataSession:
    session_id: str
    source_file: Optional[str]
    raw_schema: Dict[str, str]
    cleaned_df: Optional[pd.DataFrame]
    analysis_result: Optional[Dict[str, Any]]
    chart_config: Optional[Dict[str, Any]]
    audit_log: List[Dict[str, Any]]  # 完整審計軌跡
    pii_masked: bool
```

### 2. Tool Registry (工具註冊表)

定義標準化 JSON Schema，約束 Gemma 4 輸出格式：

```json
{
  "tool": "sql_executor",
  "arguments": {
    "query": "SELECT category, SUM(sales) FROM data_table GROUP BY category"
  }
}
```

支援工具：
- `sql_executor`: DuckDB SQL 執行
- `data_cleaner`: 清洗策略 (drop_nulls, fill_mean, mask_pii)
- `chart_generator`: 圖表配置生成 (line, bar, pie, scatter)

### 3. GemmaEngine (推理引擎)

支援雙模式：
- **Mock 模式**: 規則匹配，用於開發測試（無需模型）
- **Real 模式**: 連接 HuggingFace Transformers，使用真實 Gemma 4 模型

```python
# 真實模型部署（需下載模型或連接 HF）
agent = AuraDataAgent(
    model_path="google/gemma-7b-it",  # 或本地路徑
    use_mock=False
)
```

### 4. ToolExecutor (沙盒執行器)

安全執行環境：
- ⚠️ 危險操作攔截 (DROP, DELETE, TRUNCATE)
- 🔒 PII 自動偵測與脫敏
- 📝 完整審計日誌

## 🔒 隱私與合規設計

| 機制 | 實作方式 |
|------|---------|
| **Local-First** | 所有數據處理在裝置內完成，預設不聯網 |
| **PII 脫敏** | 執行前掃描欄位名稱與樣本值，自動替換為 HASH 或 * |
| **審計軌跡** | 完整記錄工具呼叫、SQL 查詢、數據流向，支援 GDPR/CCPA 報表匯出 |
| **權限控制** | 行級/列級遮罩，限制危險操作 |

## 🗺️ 開發路線圖

| 階段 | 交付項目 | 驗證指標 |
|------|---------|---------|
| **Phase 1 (MVP)** ✅ | 單一檔案匯入、Text-to-SQL、基礎圖表、本地執行 | SQL 準確率 >85%，延遲 <2s |
| **Phase 2** | Python 分析沙盒、自動清洗/脫敏、多源關聯 | 沙盒逃逸 0 成功，PII 召回 >92% |
| **Phase 3** | Agent 流程編輯器、排程執行、SSO/RBAC、LoRA 行業模板 | 複雜任務成功率 >80% |
| **Phase 4** | 預測模型整合、協作註解、自動化報告推送 | 用戶留存提升 >40% |

## ⚠️ 風險與應對

| 風險 | 應對方案 |
|------|---------|
| 程式碼生成錯誤導致崩潰 | 靜態分析預檢、沙盒權限最小化、超時中斷 |
| 大型檔案記憶體不足 | DuckDB 外部表 + 分塊處理 + 自動取樣預覽 |
| 合規爭議 | 提供「完全離線模式」開關、本地加密儲存 (SQLCipher) |

## 📦 下一步實作建議

1. **Flutter 整合**: 使用 `flutter_duckdb` 或 WASM 綁定，建立 UI 組件
2. **沙盒安全測試**: 使用 OWASP ASVS 標準驗證隔離性
3. **效能優化**: 針對 iOS (Metal)、Android (NNAPI) 進行硬體加速
4. **LoRA 微調**: 針對特定行業（零售、金融、醫療）訓練專用模板

## 📄 License

MIT License - 可用於商業專案

---

**作者**: AuraSpace Team  
**版本**: 0.1.0 (Phase 1 MVP)  
**更新日期**: 2026-04-06
