import json
import pytest
from dataclasses import asdict
from shared.mcp import mcp_config
from shared.mcp.mcp_config import MCPServerConfig, validate_config, load_mcp_config

def valid_server():
    return {
        "server_id": "test-server",
        "name": "Test Server",
        "command": "python",
        "args": ["server.py"],
        "env": {"API_KEY": "test"},
        "transport": "stdio",
        "enabled": True,
        "startup_mode": "on_demand",
        "idle_timeout_minutes": 30,
        "operation_timeout_seconds": 60,
    }


def write_config(tmp_path, data):
    config_path = tmp_path / "mcp_servers.json"
    config_path.write_text(json.dumps(data), encoding="utf-8")
    return config_path


# Test 1: Valid config passes validation check
def test_validate_config_valid():
    config_data = {"servers": [valid_server()]}
    validate_config(config_data)


# Test 2: Empty servers list is still valid
def test_validate_config_empty_valid():
    config_data = {"servers": []}
    validate_config(config_data)


# Test 3: Rejects config that isn't a dictionary
def test_validate_config_invalid():
    false_config = ""
    with pytest.raises(ValueError):
        validate_config(false_config)


# Test 4: Rejects config where servers is missing or isn't a list
def test_validate_config_server_invalid():
    for invalid_servers in [{}, "", None]:
        config_data = {"servers": invalid_servers}
        with pytest.raises(ValueError):
            validate_config(config_data)


# Test 5: Validates entries inside the server
def test_validate_config_invalid_server_entry():
    config_data = {"servers": ["not-a-dictionary"]}

    with pytest.raises(
        ValueError,
        match = "Each server entry must be a dictionary"
    ):
        validate_config(config_data)


# Test 6: Rejects missing required fields
def test_required_fields_missing():
    required_fields = ["server_id", "name", "command"]

    for field in required_fields:
        config_data = {"servers": [valid_server()]}
        del config_data["servers"][0][field]

        with pytest.raises(
            ValueError,
            match=f"Missing required fields: {field}"
        ):
            validate_config(config_data)


# Test 7: Rejects empty required fields
def test_required_fields_empty():
    required_fields = ["server_id", "name", "command"]

    for field in required_fields:
        config_data = {"servers": [valid_server()]}
        config_data["servers"][0][field] = ""

        with pytest.raises(
            ValueError,
            match = "Server fields must be non empty strings"
        ):
            validate_config(config_data)


# Test 8: Rejects multiple missing required fields
def test_required_fields_multiple_missing():
    config_data = {
        "servers": [
            {
                "args": ["server.py"]
            }
        ]
    }

    with pytest.raises(ValueError, match="Missing required fields"):
        validate_config(config_data)


# Test 9: Rejects invalid field types
@pytest.mark.parametrize(
    "field,value",
    [
        ("server_id", 123),
        ("name", None),
        ("command", False),
        ("enabled", "yes"),
        ("idle_timeout_minutes", True),
        ("operation_timeout_seconds", 1.5),
    ],
)
def test_invalid_field_types(field, value):
    config_data = {"servers": [valid_server()]}
    config_data["servers"][0][field] = value

    with pytest.raises(ValueError):
        validate_config(config_data)


# Test 10: Rejects whitespace-only required fields
def test_required_fields_whitespace():
    required_fields = ["server_id", "name", "command"]

    for field in required_fields:
        config_data = {"servers": [valid_server()]}
        config_data["servers"][0][field] = "   \t\n"

        with pytest.raises(
            ValueError,
            match="Server fields must be non empty strings"
        ):
            validate_config(config_data)


# Test 11: Accepts valid minimal configuration
def test_valid_minimal_config():
    config_data = {
        "servers": [
            {
                "server_id": "minimal",
                "name": "Minimal Server",
                "command": "python",
            }
        ]
    }

    validate_config(config_data)


# Test 12: Accepts valid full configuration
def test_valid_full_config():
    config_data = {"servers": [valid_server()]}
    validate_config(config_data)


# Test 13: Applies optional field defaults
def test_optional_field_defaults(tmp_path, monkeypatch):
    config_data = {
        "servers": [
            {
                "server_id": "defaults",
                "name": "Defaults Server",
                "command": "python",
            }
        ]
    }

    config_path = write_config(tmp_path, config_data)
    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    servers = load_mcp_config()
    server = servers[0]

    assert server.args == ()
    assert server.env is None
    assert server.transport == "stdio"
    assert server.enabled is True
    assert server.startup_mode == "on_demand"
    assert server.idle_timeout_minutes == 45
    assert server.operation_timeout_seconds == 60


# Test 14: Rejects invalid transport types
@pytest.mark.parametrize("transport", ["http", "sse", "websocket", ""])
def test_invalid_transport(transport):
    config_data = {"servers": [valid_server()]}
    config_data["servers"][0]["transport"] = transport

    with pytest.raises(
        ValueError,
        match = "'transport' must be 'stdio'"
    ):
        validate_config(config_data)


# Test 15: Rejects invalid environment variables
@pytest.mark.parametrize(
    "env",
    [
        "NOT-A-DICTIONARY",
        ["API_KEY"],
        {"API_KEY": 123},
        {123: "value"},
    ],
)
def test_invalid_environment_variables(env):
    config_data = {"servers": [valid_server()]}
    config_data["servers"][0]["env"] = env

    with pytest.raises(ValueError):
        validate_config(config_data)


# Test 16: Rejects invalid argument formats
@pytest.mark.parametrize(
    "args",
    [
        "server.py",
        {"script": "server.py"},
        [123],
        [None],
    ],
)
def test_invalid_argument_formats(args):
    config_data = {"servers": [valid_server()]}
    config_data["servers"][0]["args"] = args

    with pytest.raises(
        ValueError,
        match = "'args' must be a list of strings"
    ):
        validate_config(config_data)


# Test 17: Rejects duplicate server IDs
def test_duplicate_server_ids(tmp_path, monkeypatch):
    first_server = valid_server()
    second_server = valid_server()
    second_server["name"] = "Second Server"

    config_data = {
        "servers": [first_server, second_server]
    }

    config_path = write_config(tmp_path, config_data)
    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    with pytest.raises(
        ValueError,
        match = "Server ID must be unique"
    ):
        load_mcp_config()


# Test 18: Handles empty server configurations
def test_load_empty_server_config(tmp_path, monkeypatch):
    config_path = write_config(tmp_path, {"servers": []})
    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    servers = load_mcp_config()

    assert servers == []


# Test 19: Handles multiple server configurations
def test_load_multiple_servers(tmp_path, monkeypatch):
    first_server = valid_server()

    second_server = valid_server()
    second_server["server_id"] = "second-server"
    second_server["name"] = "Second Server"

    config_data = {
        "servers": [first_server, second_server]
    }

    config_path = write_config(tmp_path, config_data)
    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    servers = load_mcp_config()

    assert len(servers) == 2
    assert servers[0].server_id == "test-server"
    assert servers[1].server_id == "second-server"


# Test 20: Preserves valid configuration values
def test_preserves_config_values(tmp_path, monkeypatch):
    config_data = {"servers": [valid_server()]}

    config_path = write_config(tmp_path, config_data)
    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    servers = load_mcp_config()
    server = servers[0]

    assert server.server_id == "test-server"
    assert server.name == "Test Server"
    assert server.command == "python"
    assert server.args == ("server.py",)
    assert server.env == {"API_KEY": "test"}
    assert server.transport == "stdio"
    assert server.enabled is True
    assert server.startup_mode == "on_demand"
    assert server.idle_timeout_minutes == 30
    assert server.operation_timeout_seconds == 60


# Test 21: Handles malformed configuration files
def test_malformed_config_file(tmp_path, monkeypatch):
    config_path = tmp_path / "mcp_servers.json"
    config_path.write_text("{invalid json", encoding = "utf-8")

    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    with pytest.raises(json.JSONDecodeError):
        load_mcp_config()


# Test 22: Handles unexpected configuration fields
def test_unexpected_config_fields(tmp_path, monkeypatch):
    server_data = valid_server()
    server_data["unexpected_field"] = "ignored"

    config_path = write_config(
        tmp_path,
        {"servers": [server_data]}
    )
    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    servers = load_mcp_config()

    assert len(servers) == 1
    assert not hasattr(servers[0], "unexpected_field")


# Test 23: Handles missing configuration file
def test_missing_config_file(tmp_path, monkeypatch):
    config_path = tmp_path / "missing.json"
    monkeypatch.setattr(mcp_config, "CONFIG_PATH", config_path)

    with pytest.raises(FileNotFoundError):
        load_mcp_config()


# Test 24: Validates configuration serialization round-trip
def test_config_serialization_round_trip():
    original = MCPServerConfig(
        server_id="test-server",
        name="Test Server",
        command="python",
        args=("server.py",),
        env={"API_KEY": "test"},
    )

    serialized = json.dumps(asdict(original))
    restored_data = json.loads(serialized)

    validate_config({"servers": [restored_data]})

    assert restored_data["server_id"] == original.server_id
    assert restored_data["name"] == original.name
    assert restored_data["command"] == original.command
    assert restored_data["args"] == ["server.py"]
    assert restored_data["env"] == {"API_KEY": "test"}
