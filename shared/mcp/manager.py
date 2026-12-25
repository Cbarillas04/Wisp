import asyncio
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from shared.mcp.monitored_dispatcher import MonitoredDispatcher

class MCPManager:
    def __init__(self, server_configs):
        self.active_connections = {}
        self.server_health = {}
        self.server_configuration = server_configs
        self.lock = asyncio.Lock()

    async def _handle_dispatcher_exit(self, server_id):
        async with self.lock:
            if server_id in self.active_connections:
                self.server_health[server_id] = "unhealthy"

    # Check for nonactive server
    def _server_not_active(self, server_id):
        return server_id not in self.active_connections

    # Get the session of a connected server (raises if it isn't connected)
    def _get_session(self, server_id):
        if self._server_not_active(server_id):
            raise ValueError(f"No active connection for {server_id}")
        session, stack = self.active_connections[server_id]
        return session

    # Find a server's config by id, None otherwise
    def _find_config(self, server_id):
        for s in self.server_configuration:
            if s.server_id == server_id:
                return s
        return None

    # tools, resources, or prompts from one server
    async def _list_one(self, server_id, list_name, attr):
        session = await self._ensure_connected(server_id)
        listing = await getattr(session, list_name)()
        return getattr(listing, attr)

    # List the tools, resources, or prompts from every connected server
    async def _list_all(self, list_name, attr):
        results = {}
        # Loop over a copy so a disconnect can't affect the dictionary
        for server_id in list(self.active_connections):
            if self.server_health.get(server_id) in ("unhealthy", "recovering", "unavailable"):
                continue
            session = self._get_session(server_id)
            listing = await getattr(session, list_name)()
            results[server_id] = getattr(listing, attr)
        return results

    # Connects lazy servers on first use
    async def _ensure_connected(self, server_id):
        health = self.server_health.get(server_id)
        if health in ("unhealthy", "recovering", "unavailable"):
            raise RuntimeError(f"Server {server_id} is {health}")

        if self._server_not_active(server_id):
            config = self._find_config(server_id)
            if config is None or not config.enabled:
                raise ValueError(f"No active connection for {server_id}")
            await self.connect_server(config)
        return self._get_session(server_id)

    # Connect to server and save session
    async def connect_server(self, server_config):
        if server_config.server_id in self.active_connections:
            return True

        stdio_server = StdioServerParameters(
            command = server_config.command,
            args = server_config.args,
            env = server_config.env
        )

        stack = AsyncExitStack()
        try:
            async with self.lock:
                if server_config.server_id in self.active_connections:
                    return True
                read, write = await stack.enter_async_context(stdio_client(stdio_server))
                dispatcher = MonitoredDispatcher(read, write, on_exit = lambda: self._handle_dispatcher_exit(server_config.server_id))
                session = await stack.enter_async_context(ClientSession(server_config))
                await session.initialize()
                self.active_connections[server_config.server_id] = session, stack
                self.server_health[server_config.server_id] = "healthy"
                return True
        except Exception:
            await stack.aclose()
            raise

    # Close a server connection
    async def disconnect_server(self, server_id):
        async with self.lock:
            if server_id in self.active_connections:
                _, stack = self.active_connections.pop(server_id)
                await stack.aclose()

    # Find servers that are enabled and eager
    async def initialize(self):
        for s in self.server_configuration:
            if s.enabled and s.startup_mode == "eager":
                attempt = 1
                while attempt <= 3:
                    try:
                        await self.connect_server(s)
                        break
                    except Exception as e:
                        attempt += 1
                        print(f"{e}; {s.server_id}")
                        if attempt <= 3:
                            await asyncio.sleep(2)

    # Find tools connected to a server
    async def get_server_tools(self, server_id):
        return await self._list_one(server_id, "list_tools", "tools")

    # Retrieve tools from all connected MCP servers
    async def get_all_tools(self):
        return await self._list_all("list_tools", "tools")

    # Find resources connected to a server
    async def get_server_resources(self, server_id):
        return await self._list_one(server_id, "list_resources", "resources")

    # Retrieve resources from all connected MCP servers
    async def get_all_resources(self):
        return await self._list_all("list_resources", "resources")

    # Find prompts connected to a server
    async def get_server_prompts(self, server_id):
        return await self._list_one(server_id, "list_prompts", "prompts")

    # Retrieve prompts from all connected MCP servers
    async def get_all_prompts(self):
        return await self._list_all("list_prompts", "prompts")

    # Recover a server
    async def recover_server(self, server_id):
        if self._server_not_active(server_id):
            raise ValueError(f"No active connection for {server_id}")
        # Confirm server is unhealthy and disconnect
        if self.server_health[server_id] == "unhealthy":
            config = self._find_config(server_id)
            if config is None:
                raise ValueError(f"Config not found for {server_id}")
            self.server_health[server_id] = "recovering"
            try:
                await self.disconnect_server(server_id)
            except Exception as e:
                self.server_health[server_id] = "unavailable"
                raise RuntimeError(f"Unable to disconnect {server_id}") from e


            # Attempt recovery
            attempt = 1
            success = False
            while attempt < 3:
                try:
                    await self.connect_server(config)
                    success = True
                    break
                except Exception as e:
                    # Log failure
                    print(f"Connection attempt {attempt} failed; {e}")
                    attempt += 1

            if not success:
                self.server_health[server_id] = "unavailable"
        else:
            raise ValueError("Server can only recover when unhealthy")

    # Call a server tool by name
    async def call_tool(self, server_id, tool_name, args, timeout = None):
        session = await self._ensure_connected(server_id)
        if timeout is None:
            config = self._find_config(server_id)
            timeout = config.operation_timeout_seconds
        try:
            return await asyncio.wait_for(
                session.call_tool(tool_name, arguments = args), timeout
            )
        except asyncio.TimeoutError:
            self.server_health[server_id] = "unhealthy"
            raise

    # Read a server resource
    async def read_resource(self, server_id, uri, timeout = None):
        session = await self._ensure_connected(server_id)
        if timeout is None:
            config = self._find_config(server_id)
            timeout = config.operation_timeout_seconds
        try:
            return await asyncio.wait_for(
                session.read_resource(uri), timeout
            )
        except asyncio.TimeoutError:
            self.server_health[server_id] = "unhealthy"
            raise

    # Get a server prompt
    async def get_prompt(self, server_id, prompt_name, args = None, timeout = None):
        session = await self._ensure_connected(server_id)
        if timeout is None:
            config = self._find_config(server_id)
            timeout = config.operation_timeout_seconds
        try:
            return await asyncio.wait_for(
                session.get_prompt(prompt_name, arguments = args), timeout
            )
        except asyncio.TimeoutError:
            self.server_health[server_id] = "unhealthy"
            raise