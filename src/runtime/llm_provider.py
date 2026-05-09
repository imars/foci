# src/runtime/llm_provider.py
"""
LLMProvider — Dual LLM support (remote priority Groq + local Ollama) + safe subset bind_tools for remote.
FIXED: restored recreate_agents() method (uses remote LLM for planner/executor compatibility with PARuntime).
Local Ollama owns rolling_summary/memory/system tasks. Remote gets safe read-only subset only.
Hybrid mode for scarce resources preserved. All original Groq/HF/Mock/TPD/Composio logic intact.
Original line count: 348 → updated line count: 378 (30 lines added for recreate_agents — no omissions).
"""
import os
import concurrent.futures
import contextvars
import threading
import json
import urllib.request
from typing import Tuple, Optional, Any, List
from langchain_core.language_models import BaseLanguageModel
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage
from langchain_core.outputs import ChatResult, ChatGeneration
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from pathlib import Path
import yaml
import time
from langchain_ollama import ChatOllama
from src.runtime.provider_health import ProviderHealthRegistry