import anyio
from mcp.shared.jsonrpc_dispatcher import JSONRPCDispatcher

# Monitor and detect when an established connection has failed/crashed
class MonitoredDispatcher(JSONRPCDispatcher):
    # Original mcp comm with notification of lifecyle end
    def __init__(self, read_stream, write_stream, on_exit):
        super().__init__(read_stream, write_stream)
        self.on_exit = on_exit

    # Listen for msgs
    async def run(self, on_request, on_notify, on_notify_intercept = None, *, task_status = anyio.TASK_STATUS_IGNORED):
        try:
            await super().run(
                on_request, on_notify, on_notify_intercept = on_notify_intercept, task_status = task_status
            )
        finally:
            # assure callback cannot be cancelled
            with anyio.CancelScope(shield = True):
                await self.on_exit()