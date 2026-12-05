from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

class MCPManager:
    def __init__(self, server_configs):
        self.active_connections = {}
        self.server_configuration = server_configs

    # Connect to server and save session
    async def connect_server(self, server_config):
        stdio_server = StdioServerParameters(
            command = server_config.command,
            args = server_config.args,
            env = server_config.env
        )
        stack = AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(stdio_client(stdio_server))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            self.active_connections[server_config.server_id] = session, stack
        except Exception:
            await stack.aclose()
            raise

    # Close a server connection
    async def disconnect_server(self, server_id):
        if server_id in self.active_connections:
            session, stack = self.active_connections.pop(server_id)
            await stack.aclose()

    # Find servers that are enabled and eager
    async def initialize(self):
        for s in self.server_configuration:
            if s.enabled and s.startup_mode == "eager":
                await self.connect_server(s)
