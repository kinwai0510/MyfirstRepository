#!/usr/bin/env python3
"""
DataAgent based on Gemma Model
A flexible data analysis agent powered by Google's Gemma language model.
"""

import os
import json
import pandas as pd
from typing import Optional, Dict, Any, List, Union
from pathlib import Path
import re


class GemmaDataAgent:
    """
    A data agent that uses Gemma model for natural language processing
    and data analysis tasks.
    """
    
    def __init__(
        self,
        model_name: str = "google/gemma-2-9b-it",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        use_gpu: bool = True
    ):
        """
        Initialize the DataAgent with Gemma model.
        
        Args:
            model_name: HuggingFace model name for Gemma
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            use_gpu: Whether to use GPU acceleration
        """
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.use_gpu = use_gpu
        
        self.data: Optional[pd.DataFrame] = None
        self.data_name: str = "unnamed"
        self.conversation_history: List[Dict[str, str]] = []
        
        # Try to load the model
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """Load the Gemma model and tokenizer."""
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            print(f"Loading {self.model_name}...")
            
            # Determine device
            if self.use_gpu and torch.cuda.is_available():
                device = "cuda"
                print("Using GPU acceleration")
            else:
                device = "cpu"
                print("Using CPU (GPU not available or disabled)")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            
            # Load model
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                device_map="auto" if device == "cuda" else None,
                trust_remote_code=True
            )
            
            if device == "cpu":
                self.model = self.model.to(device)
            
            print(f"Model loaded successfully on {device}")
            
        except ImportError as e:
            print(f"Warning: Could not load transformers library: {e}")
            print("Install with: pip install transformers torch accelerate")
            print("Running in mock mode for demonstration")
            
        except Exception as e:
            print(f"Warning: Could not load model: {e}")
            print("Running in mock mode for demonstration")
    
    def load_data(
        self,
        data_path: Union[str, Path],
        data_name: Optional[str] = None,
        **kwargs
    ) -> pd.DataFrame:
        """
        Load data from various file formats.
        
        Args:
            data_path: Path to the data file
            data_name: Optional name for the dataset
            **kwargs: Additional arguments passed to pandas read functions
            
        Returns:
            Loaded DataFrame
        """
        path = Path(data_path)
        
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {data_path}")
        
        # Determine file type and load accordingly
        suffix = path.suffix.lower()
        
        if suffix == '.csv':
            self.data = pd.read_csv(path, **kwargs)
        elif suffix in ['.xlsx', '.xls']:
            self.data = pd.read_excel(path, **kwargs)
        elif suffix == '.json':
            self.data = pd.read_json(path, **kwargs)
        elif suffix == '.parquet':
            self.data = pd.read_parquet(path, **kwargs)
        elif suffix in ['.feather', '.arrow']:
            self.data = pd.read_feather(path, **kwargs)
        elif suffix == '.sql':
            # For SQL files, assume it's a query
            import sqlite3
            conn = sqlite3.connect(kwargs.get('database', ':memory:'))
            self.data = pd.read_sql_query(path.read_text(), conn)
            conn.close()
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
        
        self.data_name = data_name or path.stem
        self.conversation_history = []
        
        print(f"Loaded {len(self.data)} rows and {len(self.data.columns)} columns")
        print(f"Columns: {list(self.data.columns)}")
        
        return self.data
    
    def load_dataframe(
        self,
        df: pd.DataFrame,
        data_name: str = "custom_data"
    ) -> pd.DataFrame:
        """
        Load data directly from a pandas DataFrame.
        
        Args:
            df: pandas DataFrame
            data_name: Name for the dataset
            
        Returns:
            The DataFrame
        """
        self.data = df.copy()
        self.data_name = data_name
        self.conversation_history = []
        
        print(f"Loaded {len(self.data)} rows and {len(self.data.columns)} columns")
        print(f"Columns: {list(self.data.columns)}")
        
        return self.data
    
    def _generate_response(self, prompt: str) -> str:
        """
        Generate a response using the Gemma model.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated response
        """
        if self.model is None or self.tokenizer is None:
            # Mock response for demonstration
            return self._mock_response(prompt)
        
        try:
            # Format prompt for Gemma
            messages = [
                {"role": "user", "content": prompt}
            ]
            
            # Apply chat template
            formatted_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            # Tokenize
            inputs = self.tokenizer(
                formatted_prompt,
                return_tensors="pt"
            ).to(self.model.device)
            
            # Generate
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id
            )
            
            # Decode response
            response = self.tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            
            return response.strip()
            
        except Exception as e:
            print(f"Generation error: {e}")
            return self._mock_response(prompt)
    
    def _mock_response(self, prompt: str) -> str:
        """Generate a mock response when model is not available."""
        prompt_lower = prompt.lower()
        
        if 'summary' in prompt_lower or 'describe' in prompt_lower:
            if self.data is not None:
                return f"""Dataset '{self.data_name}' Summary:
- Rows: {len(self.data)}
- Columns: {len(self.data.columns)}
- Column names: {', '.join(self.data.columns)}
- Memory usage: {self.data.memory_usage(deep=True).sum() / 1024:.2f} KB

Numeric columns statistics would be shown here if model was loaded.
Categorical columns would be analyzed for unique values."""
        
        elif 'column' in prompt_lower or 'field' in prompt_lower:
            if self.data is not None:
                info = []
                for col in self.data.columns:
                    dtype = str(self.data[col].dtype)
                    nulls = self.data[col].isnull().sum()
                    info.append(f"- {col}: {dtype} ({nulls} null values)")
                return "\n".join(info)
        
        elif 'query' in prompt_lower or 'filter' in prompt_lower:
            return "To filter data, you can use pandas operations like:\ndf[df['column'] > value]\ndf.query('column > value')\ndf[df['column'].isin([values])]"
        
        elif 'analyze' in prompt_lower or 'analysis' in prompt_lower:
            return """Data Analysis Suggestions:
1. Check for missing values
2. Examine distributions of numeric columns
3. Analyze correlations between variables
4. Group by categorical columns
5. Time series analysis if date columns exist"""
        
        elif 'export' in prompt_lower or 'save' in prompt_lower:
            return """Export options:
- df.to_csv('output.csv', index=False)
- df.to_excel('output.xlsx', index=False)
- df.to_json('output.json', orient='records')
- df.to_parquet('output.parquet')"""
        
        else:
            return """I'm a DataAgent powered by Gemma. I can help you:
- Load and explore datasets
- Answer questions about your data
- Perform statistical analysis
- Generate visualizations code
- Export data in various formats

Please load data first using load_data() or load_dataframe(), then ask me questions about it."""
    
    def ask(self, question: str) -> str:
        """
        Ask a question about the loaded data.
        
        Args:
            question: Natural language question
            
        Returns:
            Response from the agent
        """
        if self.data is None:
            return "No data loaded. Please load data first using load_data() or load_dataframe()."
        
        # Create context-aware prompt
        data_info = self._get_data_context()
        
        prompt = f"""You are a helpful data analysis assistant. You have access to a dataset called '{self.data_name}'.

Dataset Information:
{data_info}

User Question: {question}

Provide a clear, concise answer. If code is needed, provide Python/pandas code examples. Focus on being helpful for data analysis tasks."""
        
        # Add conversation history for context
        self.conversation_history.append({"role": "user", "content": question})
        
        response = self._generate_response(prompt)
        
        self.conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    def _get_data_context(self) -> str:
        """Get a summary of the loaded data for context."""
        if self.data is None:
            return "No data loaded."
        
        context = []
        context.append(f"Shape: {self.data.shape[0]} rows × {self.data.shape[1]} columns")
        context.append(f"Columns: {list(self.data.columns)}")
        context.append("\nColumn Types:")
        for col in self.data.columns:
            context.append(f"  - {col}: {self.data[col].dtype}")
        
        context.append("\nFirst few rows:")
        context.append(self.data.head(3).to_string())
        
        context.append("\nMissing Values:")
        missing = self.data.isnull().sum()
        if missing.sum() == 0:
            context.append("  No missing values")
        else:
            for col, count in missing[missing > 0].items():
                context.append(f"  - {col}: {count} ({count/len(self.data)*100:.1f}%)")
        
        return "\n".join(context)
    
    def analyze(self, task: str = "comprehensive") -> str:
        """
        Perform automated data analysis.
        
        Args:
            task: Type of analysis ('comprehensive', 'quick', 'statistical', 'categorical')
            
        Returns:
            Analysis results
        """
        if self.data is None:
            return "No data loaded."
        
        analysis_prompt = f"""Perform a {task} analysis of the dataset '{self.data_name}'.

{self._get_data_context()}

Provide insights about:
1. Data quality (missing values, duplicates)
2. Statistical summaries for numeric columns
3. Value distributions for categorical columns
4. Potential patterns or anomalies
5. Recommendations for further analysis"""
        
        return self._generate_response(analysis_prompt)
    
    def generate_code(self, task: str) -> str:
        """
        Generate pandas code for a specific task.
        
        Args:
            task: Description of the task
            
        Returns:
            Generated Python code
        """
        if self.data is None:
            return "No data loaded."
        
        code_prompt = f"""Generate Python pandas code to accomplish this task: {task}

Dataset: '{self.data_name}'
Columns: {list(self.data.columns)}

Provide only the code, no explanations. Make it efficient and production-ready."""
        
        response = self._generate_response(code_prompt)
        
        # Extract code blocks if present
        code_match = re.search(r'```python\n?(.*?)\n?```', response, re.DOTALL)
        if code_match:
            return code_match.group(1).strip()
        
        return response
    
    def chat(self, message: str) -> str:
        """
        Continue a conversation with the agent.
        
        Args:
            message: User message
            
        Returns:
            Agent response
        """
        return self.ask(message)
    
    def reset(self):
        """Reset the conversation history."""
        self.conversation_history = []
        print("Conversation history reset.")
    
    def save_conversation(self, filepath: Union[str, Path]):
        """Save conversation history to a file."""
        filepath = Path(filepath)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.conversation_history, f, indent=2, ensure_ascii=False)
        print(f"Conversation saved to {filepath}")
    
    def load_conversation(self, filepath: Union[str, Path]):
        """Load conversation history from a file."""
        filepath = Path(filepath)
        with open(filepath, 'r', encoding='utf-8') as f:
            self.conversation_history = json.load(f)
        print(f"Conversation loaded from {filepath}")


# Convenience function for quick usage
def create_agent(
    model_name: str = "google/gemma-2-9b-it",
    use_gpu: bool = True
) -> GemmaDataAgent:
    """
    Create a GemmaDataAgent instance.
    
    Args:
        model_name: Model identifier
        use_gpu: Whether to use GPU
        
    Returns:
        Configured DataAgent
    """
    return GemmaDataAgent(model_name=model_name, use_gpu=use_gpu)


if __name__ == "__main__":
    # Example usage
    print("=" * 60)
    print("Gemma DataAgent - Interactive Demo")
    print("=" * 60)
    
    # Create agent
    agent = create_agent()
    
    # Create sample data for demonstration
    sample_data = pd.DataFrame({
        'name': ['Alice', 'Bob', 'Charlie', 'Diana', 'Eve'],
        'age': [25, 30, 35, 28, 32],
        'city': ['NYC', 'LA', 'Chicago', 'NYC', 'LA'],
        'salary': [75000, 82000, 95000, 78000, 88000],
        'department': ['Engineering', 'Marketing', 'Engineering', 'HR', 'Marketing']
    })
    
    # Load sample data
    agent.load_dataframe(sample_data, "employees")
    
    print("\n" + "=" * 60)
    print("Sample Questions to Try:")
    print("=" * 60)
    print("1. 'What is the average salary?'")
    print("2. 'Show me employees in NYC'")
    print("3. 'Analyze the data'")
    print("4. 'Generate code to group by department'")
    print("=" * 60)
    
    # Example queries
    print("\nExample Query 1: Dataset Summary")
    print("-" * 60)
    response = agent.ask("Can you summarize this dataset?")
    print(response)
    
    print("\n" + "=" * 60)
    print("Interactive mode: Type your questions (or 'quit' to exit)")
    print("=" * 60)
    
    # Uncomment below for interactive mode
    # while True:
    #     user_input = input("\nYou: ")
    #     if user_input.lower() in ['quit', 'exit', 'q']:
    #         break
    #     response = agent.ask(user_input)
    #     print(f"\nAgent: {response}")
