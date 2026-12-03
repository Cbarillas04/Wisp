import json
from operator import truediv
from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT /"config"/"mcp_servers.json"

# Config for each connection
@dataclass(frozen = True)
class MCPServerConfig:
    server_id: str
    name: str
    command: str
    args: tuple[str, ...] = ()
    env: dict[str, str] | None = None
    transport: str = "stdio"
    enabled: bool = True
    start_model: str = "on_demand"
    idle_timeout_minutes: int = 45
    operation_timeout_minutes: int = 30