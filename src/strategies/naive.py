"""
Naive fact-checking strategy.
Simple baseline: concatenate docs + call LLM once.
"""

import json
import logging
from typing import Dict, Any, Sequence
from ..core import DeepSeekClient, extract_json, normalize_docs, normalize_label
from src.labeling import DEFAULT_LABELS
from src.prompts import build_naive_system_prompt

# Setup logger
logger = logging.getLogger(__name__)


class NaiveStrategy:
    """Simple fact-checking: concatenate docs and call LLM once."""
    
    def __init__(
        self,
        client: DeepSeekClient,
        max_docs: int = 6,
        max_chars: int = 6000,
        retries: int = 2,
        labels: Sequence[str] | None = None,
        domain_name: str = "scientific",
        third_label_description: str = "There is insufficient evidence to make a determination.",
    ):
        """
        Initialize naive strategy.
        
        Args:
            client: DeepSeekClient instance
            max_docs: Maximum number of docs to include
            max_chars: Maximum total characters of docs
            retries: Retries for JSON parsing failures
        """
        self.client = client
        self.max_docs = max_docs
        self.max_chars = max_chars
        self.retries = retries
        self.labels = list(labels or DEFAULT_LABELS)
        self.third_label = self.labels[2]
        self.system_prompt = build_naive_system_prompt(
            labels=self.labels,
            domain_name=domain_name,
            third_label_description=third_label_description,
        )
    
    def predict(self, example: Dict[str, Any]) -> Dict[str, Any]:
        """
        Predict label for example.
        
        Args:
            example: Dict with 'claim' and 'doc_associated' or 'evidence'
            
        Returns:
            {
                "pred_label": active label schema,
                "pred_rationale": "explanation",
                "llm_raw": "raw LLM response"
            }
        """
        claim = example.get("claim", "")
        docs = normalize_docs(example, self.max_docs, self.max_chars)
        
        user_prompt = f"""Claim: {claim}

Documents:
{docs}

Determine the relationship between the claim and documents."""
        
        pred_label = self.third_label
        pred_rationale = ""
        llm_raw = ""
        
        for attempt in range(self.retries):
            try:
                logger.debug(f"NaiveStrategy: Calling LLM (attempt {attempt+1}/{self.retries})")
                llm_raw = self.client.chat(self.system_prompt, user_prompt)
                logger.debug(f"NaiveStrategy: Got LLM response ({len(llm_raw)} chars)")
                result = extract_json(llm_raw)
                
                label = result.get("label", self.third_label)
                pred_label = normalize_label(label, labels=self.labels)
                pred_rationale = result.get("rationale", "")
                logger.info(f"NaiveStrategy: Success - label={pred_label}")
                break
            
            except Exception as e:
                logger.warning(f"NaiveStrategy attempt {attempt+1} failed: {type(e).__name__}: {str(e)}")
                if attempt == self.retries - 1:
                    # Last attempt failed, use default
                    logger.error(f"NaiveStrategy: All {self.retries} retries exhausted")
                    pred_label = self.third_label
                    pred_rationale = f"Failed to parse LLM response after {self.retries} attempts: {str(e)}"
                # Else retry
        
        return {
            "pred_label": pred_label,
            "pred_rationale": pred_rationale,
            "llm_raw": llm_raw
        }
