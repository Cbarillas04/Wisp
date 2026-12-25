import pytest
import asyncio
from unittest.mock import AsyncMock, patch, call
from shared.mcp.manager import MCPManager
from shared.mcp.mcp_config import MCPServerConfig

# Test 1: Only connects enabled servers with eager startup
@pytest.mark.asyncio
async def test_initialize_connections():
    configs = [
        MCPServerConfig(
            server_id = "eager_server",
            name = "eager_server",
            command = "python",
            enabled = True,
            startup_mode = "eager"),
        MCPServerConfig(
            server_id = "on_demand_server",
            name = "on_demand_server",
            command = "python",
            enabled = True,
            startup_mode = "on_demand"),
        MCPServerConfig(
            server_id = "disabled_server",
            name = "disabled_server",
            command = "python",
            enabled = False,
            startup_mode = "eager")
    ]
    manager = MCPManager(configs)
    manager.connect_server = AsyncMock()
    await manager.initialize()

    manager.connect_server.assert_awaited_once_with(configs[0])

# Test 2: Continues when one server fails to connect
@pytest.mark.asyncio
async def test_initialize_continues():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="eager"
        ),
        MCPServerConfig(
            server_id="2",
            name="Server 2",
            command="python",
            enabled=True,
            startup_mode="eager"
        ),
    ]
    manager = MCPManager(configs)

    count = 0
    async def active_connection_helper(config):
        nonlocal count
        count += 1
        if config.server_id == "1":
            raise RuntimeError("Connection failed")
        dummy_session = object()
        dummy_stack = object()
        manager.active_connections[config.server_id] = (dummy_session, dummy_stack)

    manager.connect_server = active_connection_helper
    await manager.initialize()

    assert count == 4
    assert len(manager.active_connections) == 1
    assert "2" in manager.active_connections
    assert "1" not in manager.active_connections

# Test 3: Connects to server successfully
@pytest.mark.asyncio
async def test_connect_server_success():
    configs = [
        MCPServerConfig(
            server_id = "1",
            name = "Server 1",
            command = "python",
            enabled = True,
            startup_mode = "on_demand"
        )
    ]
    manager = MCPManager(configs)
    with patch("shared.mcp.manager.stdio_client") as mock_stdio, \
        patch("shared.mcp.manager.ClientSession") as mock_client:
        mock_session = AsyncMock()
        mock_client.return_value.__aenter__.return_value = mock_session
        mock_session.intialize.return_value = None
        # read & write stream for stdio
        mock_stdio.return_value.__aenter__.return_value = (object(), object())
        result = await manager.connect_server(configs[0])
        session, stack = manager.active_connections[configs[0].server_id]

        assert result == True
        assert configs[0].server_id in manager.active_connections
        assert session is mock_session
        assert manager.server_health[configs[0].server_id] == "healthy"

# Test 4: Fails to connect server and raises RuntimeError
@pytest.mark.asyncio
async def test_connect_server_failure():
    configs = [
        MCPServerConfig(
            server_id = "1",
            name = "Server 1",
            command = "python",
            enabled = True,
            startup_mode = "on_demand"
        )
    ]
    manager = MCPManager(configs)
    with patch("shared.mcp.manager.stdio_client") as mock_stdio, \
            patch("shared.mcp.manager.ClientSession") as mock_client, \
            patch("shared.mcp.manager.AsyncExitStack") as mock_stack:
        mock_session = AsyncMock()
        dummy_stack = AsyncMock()
        # stdio_client & ClientSession stream
        dummy_stack.enter_async_context.side_effect = [(object(), object()), mock_session]

        mock_stack.return_value = dummy_stack
        mock_client.return_value.__aenter__.return_value = mock_session
        mock_session.initialize.side_effect = RuntimeError("Initialization failed")
        # read & write stream for stdio
        mock_stdio.return_value.__aenter__.return_value = (object(), object())

        with pytest.raises(RuntimeError, match = "Initialization failed"):
            await manager.connect_server(configs[0])
        dummy_stack.aclose.assert_awaited_once()
        assert "1" not in manager.active_connections
        assert len(manager.active_connections) == 0
        assert len(manager.server_health) == 0

# Test 5: Server disconnects session
@pytest.mark.asyncio
async def test_disconnect_server():
    configs = [
        MCPServerConfig(
            server_id = "1",
            name = "Server 1",
            command = "python",
            enabled = True,
            startup_mode = "eager"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock
    mock_stack = AsyncMock()

    manager.active_connections[configs[0].server_id] = mock_session , mock_stack
    await manager.disconnect_server(configs[0].server_id)

    assert configs[0].server_id not in manager.active_connections
    mock_stack.aclose.assert_awaited_once()

# Test 6: Attempt to disconnect an inactive server
@pytest.mark.asyncio
async def test_disconnect_server_inactive():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="eager"
        )
    ]
    manager = MCPManager(configs)

    assert configs[0].server_id not in manager.active_connections
    await manager.disconnect_server(configs[0].server_id)
    assert configs[0].server_id not in manager.active_connections

# Test 7: rejects unhealth servers
@pytest.mark.asyncio
async def test_ensure_connected():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="eager"
        )
    ]
    manager = MCPManager(configs)

    manager.server_health[configs[0].server_id] = "unhealthy"

    with pytest.raises(RuntimeError):
        await manager._ensure_connected(configs[0].server_id)
    assert configs[0].server_id not in manager.active_connections

# Test 8: ensure_connected connects an enabled server if labeled on_demand
@pytest.mark.asyncio
async def test_ensure_connected_lazy():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()
    mock_stack = AsyncMock()

    async def active_connection_helper(config):
        manager.active_connections[config.server_id] = (
            mock_session,
            mock_stack
        )

    manager.connect_server = AsyncMock(side_effect = active_connection_helper)

    session = await manager._ensure_connected(configs[0].server_id)

    manager.connect_server.assert_awaited_once_with(configs[0])
    assert session is mock_session
    assert "1" in manager.active_connections

# Test 9: ensure_connected returns an existing session without reconnecting
@pytest.mark.asyncio
async def test_ensure_connected_already_active():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)

    mock_session = AsyncMock()
    mock_stack = AsyncMock()
    manager.active_connections["1"] = (mock_session, mock_stack)
    manager.connect_server = AsyncMock()

    session = await manager._ensure_connected("1")

    manager.connect_server.assert_not_awaited()
    assert session is mock_session

# Test 10: ensure_connected rejects a disabled server
@pytest.mark.asyncio
async def test_ensure_connected_disabled():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=False,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    manager.connect_server = AsyncMock()

    with pytest.raises(ValueError):
        await manager._ensure_connected("1")

    manager.connect_server.assert_not_awaited()

# Test 11: ensure_connected rejects an unknown server
@pytest.mark.asyncio
async def test_ensure_connected_unknown_server():
    manager = MCPManager([])
    manager.connect_server = AsyncMock()

    with pytest.raises(ValueError):
        await manager._ensure_connected("unknown")

    manager.connect_server.assert_not_awaited()

# Test 12: ensure_connected rejects servers in an unhealthy state
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "health",
    ["unhealthy", "recovering", "unavailable"]
)
async def test_ensure_connected_unhealthy(health):
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    manager.server_health["1"] = health
    manager.connect_server = AsyncMock()

    with pytest.raises(RuntimeError):
        await manager._ensure_connected("1")

    manager.connect_server.assert_not_awaited()

# Test 13: Successfully retrieves from MCP server
@pytest.mark.asyncio
async def test_list_one():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()

    manager._ensure_connected = AsyncMock()
    manager._ensure_connected.return_value = mock_session

    mock_result = AsyncMock()
    mock_result.tools = [
        {"name": "search", "description": "Search the web"},
        {"name": "read_file", "description": "Read a file"}
    ]
    mock_session.list_tools.return_value = mock_result
    manager._ensure_connected = AsyncMock(return_value = mock_session)
    result = await manager._list_one("1", "list_tools", "tools")

    assert result[0]["name"] == "search"
    assert result[1]["name"] == "read_file"
    manager._ensure_connected.assert_awaited_once_with("1")
    mock_session.list_tools.assert_awaited_once()

# Test 14: Raises an error if failing to fetch
@pytest.mark.asyncio
async def test_list_one_error():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()

    mock_session.list_tools.side_effect = RuntimeError("Listing failed")
    manager._ensure_connected = AsyncMock()
    manager._ensure_connected.return_value = mock_session

    with pytest.raises(RuntimeError):
        await manager._list_one("1", "list_tools", "tools")
    mock_session.list_tools.assert_awaited_once()

# Test 15: Collects results from all connected servers
@pytest.mark.asyncio
async def test_list_all():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        ),
        MCPServerConfig(
            server_id="2",
            name="Server 2",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)

    mock_session1 = AsyncMock()
    mock_session2 = AsyncMock()
    mock_stack1 = AsyncMock()
    mock_stack2 = AsyncMock()

    mock_session1.list_tools.return_value.tools = ["tool_1"]
    mock_session2.list_tools.return_value.tools = ["tool_2"]

    manager.active_connections["1"] = (mock_session1, mock_stack1)
    manager.active_connections["2"] = (mock_session2, mock_stack2)

    result = await manager._list_all("list_tools", "tools")

    assert result["1"], result["2"] == ["tool_1", "tool_2"]
    mock_session1.list_tools.assert_awaited_once()
    mock_session2.list_tools.assert_awaited_once()

# Test 16: Unhealthy servers are skipped
@pytest.mark.asyncio
async def test_list_all_skips_unhealthy():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        ),
        MCPServerConfig(
            server_id="2",
            name="Server 2",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)

    mock_session1 = AsyncMock()
    mock_session2 = AsyncMock()
    mock_stack1 = AsyncMock()
    mock_stack2 = AsyncMock()

    mock_session1.list_tools.return_value.tools = ["tool_1"]

    manager.active_connections["1"] = (mock_session1, mock_stack1)
    manager.active_connections["2"] = (mock_session2, mock_stack2)

    manager.server_health["2"] = "unhealthy"

    result = await manager._list_all("list_tools", "tools")

    assert result["1"] == ["tool_1"]
    mock_session1.list_tools.assert_awaited_once()
    mock_session2.list_tools.assert_not_awaited()

# Test 17: Successfully executes an MCP tool
@pytest.mark.asyncio
async def test_call_tool():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()
    mock_result = AsyncMock()

    mock_session.call_tool.return_value = mock_result
    manager._ensure_connected = AsyncMock(return_value = mock_session)

    result = await manager.call_tool("1", "search", {"query": "Python"})

    assert result is mock_result
    manager._ensure_connected.assert_awaited_once_with("1")
    mock_session.call_tool.assert_awaited_once_with("search", arguments = {"query": "Python"})

# Test 18: call_tool handles a timeout
@pytest.mark.asyncio
async def test_call_tool_timeout():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand",
            operation_timeout_seconds=0.01
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()

    async def delayed_call(*args, **kwargs):
        await asyncio.sleep(0.1)

    mock_session.call_tool.side_effect = delayed_call
    manager._ensure_connected = AsyncMock(return_value=mock_session)

    with pytest.raises(asyncio.TimeoutError):
        await manager.call_tool("1", "search", {"query": "Python"})
    assert manager.server_health["1"] == "unhealthy"

# Test 19: call_tool propagates an execution error
@pytest.mark.asyncio
async def test_call_tool_error():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()

    mock_session.call_tool.side_effect = RuntimeError("Tool execution failed")
    manager._ensure_connected = AsyncMock(return_value = mock_session)

    with pytest.raises(RuntimeError, match = "Tool execution failed"):
        await manager.call_tool("1", "search", {"query": "Python"})

# Test 20: read_resource successfully reads a resource
@pytest.mark.asyncio
async def test_read_resource():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()
    mock_result = AsyncMock()

    mock_session.read_resource.return_value = mock_result
    manager._ensure_connected = AsyncMock(return_value = mock_session)

    result = await manager.read_resource("1", "file://example.txt")

    assert result is mock_result
    manager._ensure_connected.assert_awaited_once_with("1")
    mock_session.read_resource.assert_awaited_once_with("file://example.txt")

# Test 21: read_resource handles a timeout
@pytest.mark.asyncio
async def test_read_resource_timeout():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand",
            operation_timeout_seconds=0.01
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()

    async def delayed_read(*args, **kwargs):
        await asyncio.sleep(0.1)

    mock_session.read_resource.side_effect = delayed_read
    manager._ensure_connected = AsyncMock(return_value=mock_session)

    with pytest.raises(asyncio.TimeoutError):
        await manager.read_resource("1", "file:///example.txt")
    assert manager.server_health["1"] == "unhealthy"

# Test 22: get_prompt successfully retrieves a prompt
@pytest.mark.asyncio
async def test_get_prompt():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()
    mock_result = AsyncMock()

    mock_session.get_prompt.return_value = mock_result
    manager._ensure_connected = AsyncMock(return_value=mock_session)

    result = await manager.get_prompt("1", "summarize", {"text": "Hello"})

    assert result is mock_result
    manager._ensure_connected.assert_awaited_once_with("1")
    mock_session.get_prompt.assert_awaited_once_with(
        "summarize",
        arguments = {"text": "Hello"}
    )

# Test 23: get_prompt handles a timeout
@pytest.mark.asyncio
async def test_get_prompt_timeout():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand",
            operation_timeout_seconds=0.01
        )
    ]
    manager = MCPManager(configs)
    mock_session = AsyncMock()

    async def delayed_prompt(*args, **kwargs):
        await asyncio.sleep(0.1)

    mock_session.get_prompt.side_effect = delayed_prompt
    manager._ensure_connected = AsyncMock(return_value=mock_session)

    with pytest.raises(asyncio.TimeoutError):
        await manager.get_prompt("1", "summarize", {"text": "Hello"})
    assert manager.server_health["1"] == "unhealthy"

# Test 24: Successfully recovers an unhealthy server
@pytest.mark.asyncio
async def test_recover_server_success():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)

    mock_session = AsyncMock()
    mock_stack = AsyncMock()

    manager.active_connections["1"] = (mock_session, mock_stack)
    manager.server_health["1"] = "unhealthy"

    manager.connect_server = AsyncMock(
        side_effect=lambda config: (
            manager.active_connections.update({
                "1": (AsyncMock(), AsyncMock())
            }),
            manager.server_health.update({"1": "healthy"})
        )
    )

    await manager.recover_server("1")

    manager.connect_server.assert_awaited_once_with(configs[0])
    assert manager.server_health["1"] == "healthy"
    assert "1" in manager.active_connections

# Test 25: Marks server unavailable after failed retries
@pytest.mark.asyncio
async def test_recover_server_failure():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)

    manager.active_connections["1"] = (AsyncMock(), AsyncMock())
    manager.server_health["1"] = "unhealthy"
    manager.connect_server = AsyncMock(
        side_effect = RuntimeError("Connection failed")
    )

    await manager.recover_server("1")

    assert manager.server_health["1"] == "unavailable"
    assert manager.connect_server.await_count == 2
    assert "1" not in manager.active_connections

# Test 26: Raises an error when disconnection fails
@pytest.mark.asyncio
async def test_recover_server_disconnect_failure():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)

    mock_session = AsyncMock()
    mock_stack = AsyncMock()

    manager.active_connections["1"] = (mock_session, mock_stack)
    manager.server_health["1"] = "unhealthy"

    manager.disconnect_server = AsyncMock(
        side_effect=RuntimeError("Disconnection failed")
    )
    manager.connect_server = AsyncMock()

    with pytest.raises(RuntimeError, match="Unable to disconnect 1"):
        await manager.recover_server("1")

    assert manager.server_health["1"] == "unavailable"
    manager.disconnect_server.assert_awaited_once_with("1")
    manager.connect_server.assert_not_awaited()

# Test 27: Rejects recovery when server isn't unhealthy
@pytest.mark.asyncio
async def test_recover_server_not_unhealthy():
    configs = [
        MCPServerConfig(
            server_id="1",
            name="Server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)

    manager.active_connections["1"] = (AsyncMock(), AsyncMock())
    manager.server_health["1"] = "healthy"
    manager.connect_server = AsyncMock()

    with pytest.raises(ValueError, match = "Server can only recover when unhealthy"):
        await manager.recover_server("1")
    manager.connect_server.assert_not_awaited()

# Test 28: Assure that manager lock and double check are working
# to prevent duplicate MCP connections
@pytest.mark.asyncio
async def test_concurrency():
    configs = [
        MCPServerConfig(
            server_id="server 1",
            name="server 1",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        ),
        MCPServerConfig(
            server_id="server 2",
            name="server 2",
            command="python",
            enabled=True,
            startup_mode="on_demand"
        )
    ]
    manager = MCPManager(configs)
    initialization_started = asyncio.Event()
    allow_initialization = asyncio.Event()

    with patch("shared.mcp.manager.stdio_client") as mock_stdio, \
            patch("shared.mcp.manager.ClientSession") as mock_client:
        mock_session = AsyncMock()

        mock_stdio.return_value.__aenter__.return_value = (object(), object())
        mock_client.return_value.__aenter__.return_value = mock_session
        async def mock_initialize():
            initialization_started.set()
            await allow_initialization.wait()

        mock_session.initialize.side_effect = mock_initialize

        first = asyncio.create_task(manager.connect_server(configs[0]))

        await initialization_started.wait()

        second = asyncio.create_task(manager.connect_server(configs[0]))

        await asyncio.sleep(0)

        allow_initialization.set()

        await asyncio.gather(first, second)

        assert mock_client.call_count == 1
        assert mock_stdio.call_count == 1

# Test 29: Startup retry; test should succeed on 2nd attempt
@pytest.mark.asyncio
async def test_initialize_retry_success():
    config = MCPServerConfig(
        server_id="server 1",
        name="server 1",
        command="python",
        enabled=True,
        startup_mode="eager"
    )
    manager = MCPManager([config])

    with patch.object(manager, "connect_server") as mock_connect:
        mock_connect.side_effect = [
            RuntimeError("Connection failed"),
            True
        ]

        with patch("shared.mcp.manager.asyncio.sleep", new_callable = AsyncMock) as mock_sleep:
            await manager.initialize()

    assert mock_connect.call_count == 2
    assert mock_sleep.await_count == 1
    mock_sleep.assert_awaited_once_with(2)

# Test 30: All startup retires fail
@pytest.mark.asyncio
async def test_initialize_all_retries_fail():
    config = MCPServerConfig(
        server_id="server 1",
        name="Server 1",
        command="python",
        enabled=True,
        startup_mode="eager"
    )

    manager = MCPManager([config])

    with patch.object(manager, "connect_server") as mock_connect:
        mock_connect.side_effect = RuntimeError("Connection failed")

        with patch(
            "shared.mcp.manager.asyncio.sleep",
            new_callable=AsyncMock
        ) as mock_sleep:
            await manager.initialize()

    assert mock_connect.call_count == 3
    assert mock_sleep.await_count == 2
    mock_sleep.assert_any_await(2)
    assert "server 1" not in manager.active_connections

# Test 31: Dispatched exits while server is active, health changes to unhealthy
@pytest.mark.asyncio
async def test_dispatcher_exit_marks_server_unhealth():
    config = MCPServerConfig(
        server_id="server 1",
        name="Server 1",
        command="python",
        enabled=True,
        startup_mode="eager"
    )

    manager = MCPManager([config])
    manager.active_connections["server 1"] = (AsyncMock(), AsyncMock())
    manager.server_health["server 1"] = "healthy"

    await manager._handle_dispatcher_exit("server 1")

    assert manager.server_health["server 1"] == "unhealthy"

# Test 32: Health status doesn't change if server becomes inactive first
@pytest.mark.asyncio
async def test_dispatcher_exit_marks_server_unhealth():
    config = MCPServerConfig(
        server_id="server 1",
        name="Server 1",
        command="python",
        enabled=False,
        startup_mode="on_demand"
    )
    manager = MCPManager([config])
    manager.active_connections["server 1"] = (AsyncMock(), AsyncMock())
    manager.server_health["server 1"] = "healthy"

    manager.active_connections.pop("server 1")
    await manager._handle_dispatcher_exit("server 1")

    assert manager.server_health["server 1"] == "healthy"

# Test 33:
