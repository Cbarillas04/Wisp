import os
from dataclasses import dataclass, fields
from dotenv import load_dotenv

load_dotenv()

# Settings for current model
@dataclass(frozen = True)
class ModelConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    api_key: str = "local"
    model: str = "qwen2.5-coder-7b"
    context_window: int = 16384
    max_response_tokens: int = 2500
    context_safety_margin: int = 884
    message_overhead: int = 5
    request_overhead: int = 3
    temperature: float = 0.2


# Loads default ModelConfig or.env entry overrides them
def load_config():
    defaults = ModelConfig()
    values = {}
    for field in fields(ModelConfig):
        raw = os.getenv(f"WISPS_{field.name.upper()}")
        values[field.name] = field.type(raw) if raw is not None else getattr(defaults, field.name)
    return ModelConfig(**values)