import json
from pathlib import Path
from dataclasses import dataclass, fields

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
    startup_mode: str = "on_demand" # on_demand or eager
    idle_timeout_minutes: int = 45
    operation_timeout_seconds: int = 60

def validate_config(config_data):
    if not isinstance(config_data, dict):
        raise ValueError("MCP configuration must be a JSON object")
    if not isinstance(config_data.get("servers"), list):
        raise ValueError("Must be a list containing servers")

    for s in config_data["servers"]:
        if not isinstance(s, dict):
            raise ValueError("Each server entry must be a dictionary")

        required_fields = {"server_id", "name", "command"}
        missing_fields = required_fields - s.keys()
        # three required fields exist
        if missing_fields:
            raise ValueError(f"Missing required fields: {', '.join(missing_fields)}")
        # three required fields are not None or empty
        if any(not isinstance(s[field], str) or not s[field].strip() for field in required_fields):
            raise ValueError("Server fields must be non empty strings")
        # Args must be a list containing only strings
        if "args" in s:
            if not isinstance(s["args"], list) or not all(isinstance(arg, str) for arg in s["args"]):
                raise ValueError("'args' must be a list of strings")
        # Env must be dictionary and values must be strings
        if "env" in s and s["env"] is not None:
            if not isinstance(s["env"], dict):
                raise ValueError("'env' must be a dictionary or None")
            if not all(isinstance(key, str) and isinstance(value, str) for key, value in s["env"].items()):
                raise ValueError("'env' keys and values must be strings")
        # Only allow stdio
        if "transport" in s and s["transport"] != "stdio":
            raise ValueError("'transport' must be 'stdio'")
        # enabled is a bool
        if "enabled" in s and not isinstance(s.get("enabled"), bool):
            raise ValueError("'enabled' must be a boolean")
        # start_model only accepts (on_demand or eager)
        if "startup_mode" in s and s["startup_mode"] not in ("on_demand", "eager"):
            raise ValueError("'startup_mode' must be 'on_demand' or 'eager'")
        # timeout fields (idle_timeout_minutes & operation_timeout_minutes)
        # must be int, > 0, and not a bool
        if "idle_timeout_minutes" in s:
            value = s["idle_timeout_minutes"]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("'idle_timeout_minutes' must be a positive integer")
        if "operation_timeout_seconds" in s:
            value = s["operation_timeout_seconds"]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError("'operation_timeout_seconds' must be a positive integer")

# Config loader
def load_mcp_config():
    with CONFIG_PATH.open("r", encoding = "utf-8") as file:
        config_data = json.load(file)
        validate_config(config_data)

        required_fields = {field.name for field in fields(MCPServerConfig)}
        server_ids = set()
        server_configuration = []
        for s in config_data["servers"]:
            server_data = {key: value for key, value in s.items() if key in required_fields}
            if server_data.get("args") is not None:
                server_data["args"] = tuple(server_data["args"])

            if s["server_id"] not in server_ids:
                server_ids.add(s["server_id"])
            else:
                raise ValueError(f"Server ID must be unique; Duped ID: {s['server_id']}")

            server_configuration.append(MCPServerConfig(**server_data))
        return server_configuration


# Testing
if __name__ == "__main__":
    server = MCPServerConfig(
        server_id = "filesystem",
        name = "Filesystem Server",
        command = "python"
    )

    config = load_mcp_config()
    print(config)