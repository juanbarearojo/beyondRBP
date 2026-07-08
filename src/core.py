"""
Core utilities for fact-checking with LLM.
- DeepSeekClient with automatic retry/backoff
- Data I/O utilities
- Metrics computation
- Concurrent dataset runner
"""

import json
import time
import requests
from pathlib import Path
from typing import List, Dict, Tuple, Any
from concurrent.futures import ThreadPoolExecutor
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm

from src.labeling import normalize_label as normalize_label_for_schema


class DeepSeekClient:
    """DeepSeek API client with retry logic for transient failures."""
    
    def __init__(
        self,
        api_key: str,
        model: str = "deepseek-chat",
        base_url: str = "https://api.deepseek.com",
        temperature: float = 0.0,
        timeout: int = 120
    ):
        self.api_key = api_key
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.timeout = timeout
        self.endpoint = f"{base_url}/chat/completions"
    
    def chat(self, system_prompt: str, user_prompt: str, retries: int = 3, temperature: float = None) -> str:
        """
        Send a chat request to DeepSeek API with automatic retry on transient errors.
        
        Args:
            system_prompt: System message
            user_prompt: User message
            retries: Number of retry attempts
            temperature: Optional temperature override (uses self.temperature if None)
            
        Returns:
            Response text from model
            
        Raises:
            Exception: If all retries fail
        """
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        # Use provided temperature or fall back to client default
        temp = temperature if temperature is not None else self.temperature
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temp,
            "max_tokens": 1000
        }
        
        last_error = None
        for attempt in range(retries):
            try:
                response = requests.post(
                    self.endpoint,
                    json=payload,
                    headers=headers,
                    timeout=self.timeout
                )
                
                # Retry on 429 (rate limit) or 5xx server errors
                if response.status_code == 429:
                    wait_time = 2 ** attempt  # exponential backoff
                    time.sleep(wait_time)
                    continue
                
                if response.status_code >= 500:
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)
                    continue
                
                response.raise_for_status()
                data = response.json()
                return data["choices"][0]["message"]["content"]
            
            except requests.exceptions.RequestException as e:
                last_error = e
                if attempt < retries - 1:
                    wait_time = 2 ** attempt
                    time.sleep(wait_time)
        
        raise Exception(f"DeepSeek API failed after {retries} attempts: {last_error}")


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read JSONL file into list of dicts."""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    """Write list of dicts to JSONL file."""
    ensure_parent_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def ensure_parent_dir(path: str) -> None:
    """Create parent directory if it doesn't exist."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract first JSON object from text.
    
    Args:
        text: Text containing JSON
        
    Returns:
        Parsed JSON dict
        
    Raises:
        ValueError: If no valid JSON found
    """
    # Try direct parse first (text is pure JSON)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    
    # Find first { and last } and try to parse
    start = text.find('{')
    if start == -1:
        raise ValueError("No JSON object found in text")
    
    # Try from start position onwards, looking for matching closing brace
    for end in range(len(text), start, -1):
        try:
            return json.loads(text[start:end])
        except json.JSONDecodeError:
            continue
    
    raise ValueError("No valid JSON object found in text")


def normalize_label(label: str, labels: List[str] | None = None) -> str:
    """Normalize label to standard format."""
    if label is None:
        return None
    return normalize_label_for_schema(label, labels=labels)


def normalize_docs(example: Dict[str, Any], max_docs: int = 6, max_chars: int = 6000) -> str:
    """
    Extract and normalize documents from example.
    
    Args:
        example: Data example with 'doc_associated'
        max_docs: Max number of docs to include
        max_chars: Max total characters
        
    Returns:
        Concatenated, truncated doc text
    """
    docs = []
    
    # Strict policy: only use associated documents as model input.
    if "doc_associated" in example:
        docs = example["doc_associated"]
    
    if not docs:
        return ""
    
    # Take first max_docs
    docs = docs[:max_docs]
    
    # Concatenate with markers
    text = ""
    for i, doc in enumerate(docs, 1):
        if isinstance(doc, dict):
            doc_text = doc.get("content", str(doc))
        else:
            doc_text = str(doc)
        text += f"[DOC {i}]\n{doc_text}\n\n"
        
        if len(text) > max_chars:
            text = text[:max_chars]
            break
    
    return text.strip()


def compute_metrics(
    y_true: List[str],
    y_pred: List[str],
    labels: List[str]
) -> Tuple[str, List[List[int]], Dict[str, Any]]:
    """
    Compute classification metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Label names
        
    Returns:
        (report_txt, confusion_matrix_list, metrics_dict)
    """
    # Classification report
    report_txt = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_list = cm.tolist()
    
    # Accuracy
    accuracy = sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)
    
    metrics_dict = {
        "accuracy": accuracy,
        "total_samples": len(y_true),
        "confusion_matrix": cm_list,
        "labels": labels
    }
    
    return report_txt, cm_list, metrics_dict


def run_dataset(
    strategy: Any,
    data: List[Dict[str, Any]],
    max_workers: int = 8
) -> List[Dict[str, Any]]:
    """
    Run strategy on dataset concurrently.
    
    Args:
        strategy: Strategy object with predict(example) method
        data: List of examples
        max_workers: Number of threads
        
    Returns:
        List of results in same order as input
    """
    results = [None] * len(data)
    
    def process_with_index(idx_example):
        idx, example = idx_example
        result = strategy.predict(example)
        return idx, result
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = executor.map(process_with_index, enumerate(data))
        
        for idx, result in tqdm(futures, total=len(data), desc="Processing"):
            results[idx] = result
    
    return results
