//! Dual-era (`2025-11-25` stdio & `2026-07-28` Streamable HTTP) MCP server implementation.

use std::sync::Arc;

use mesh_guard::{
    BoxFuture, DEFAULT_DISCOVERY_TTL_MS, GuardError, HttpJsonRpcHandler, HttpServerConfig,
    MAX_MCP_LINE_BYTES, McpLockfile, ProtocolEra, ToolDescriptor, UpstreamBackend,
    bind_mcp_http_listener, serve_mcp_http,
};
use serde_json::{Value, json};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncWrite, AsyncWriteExt, BufReader};

use crate::tools::{
    AEGIS_DEFAULT_SERVER_ID, AEGIS_SERVER_NAME, AEGIS_SERVER_VERSION, AegisMcpEngine,
    tool_descriptors,
};

/// Dual-era MCP server exposing all 12 deterministic Triad/Stylo/LOB tools over:
/// - MCP `2025-11-25` (`stdio` newline-delimited JSON-RPC + stateful HTTP `initialize`)
/// - MCP `2026-07-28` (`server/discover` stateless Streamable HTTP)
/// - In-process [`UpstreamBackend`] for zero-overhead `ReferenceMonitorProxy` mediation
#[derive(Debug, Clone)]
pub struct AegisMcpServer {
    server_id: String,
    era: ProtocolEra,
    discovery_ttl_ms: u64,
    engine: Arc<AegisMcpEngine>,
    descriptors: Vec<ToolDescriptor>,
}

impl Default for AegisMcpServer {
    fn default() -> Self {
        Self::new(AEGIS_DEFAULT_SERVER_ID)
    }
}

impl AegisMcpServer {
    /// Creates a new dual-era server using `server_id` (default `"upstream"`).
    #[must_use]
    pub fn new(server_id: impl Into<String>) -> Self {
        Self {
            server_id: server_id.into(),
            era: ProtocolEra::Stateless2026_07_28,
            discovery_ttl_ms: DEFAULT_DISCOVERY_TTL_MS,
            engine: Arc::new(AegisMcpEngine::new()),
            descriptors: tool_descriptors(),
        }
    }

    /// Configures the advertised [`ProtocolEra`] when acting as an [`UpstreamBackend`].
    #[must_use]
    pub const fn with_protocol_era(mut self, era: ProtocolEra) -> Self {
        self.era = era;
        self
    }

    /// Returns the deterministic catalog of all 12 MCP tool descriptors.
    #[must_use]
    pub fn descriptors(&self) -> &[ToolDescriptor] {
        &self.descriptors
    }

    /// Builds a deterministic [`McpLockfile`] pinning all 12 tool descriptors under `server_id`.
    pub fn build_lockfile(&self, server_id: &str) -> Result<McpLockfile, GuardError> {
        McpLockfile::from_discovered(server_id, &self.descriptors)
    }

    /// Handles a single MCP JSON-RPC 2.0 request/notification value.
    /// Returns `None` for notifications (no `id` field).
    #[must_use]
    pub fn handle_jsonrpc_value(&self, req: Value) -> Option<Value> {
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(Value::as_str).unwrap_or("");
        let Some(id_val) = id else {
            // JSON-RPC notification (e.g. `notifications/initialized`) -> no response frame.
            return None;
        };

        if req.get("jsonrpc").and_then(Value::as_str) != Some("2.0") {
            return Some(jsonrpc_error(
                id_val,
                -32600,
                "Invalid Request: jsonrpc must be \"2.0\"",
            ));
        }

        match method {
            // MCP 2026-07-28 stateless discovery
            "server/discover" => Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {
                    "resultType": "complete",
                    "cacheScope": "private",
                    "ttlMs": self.discovery_ttl_ms,
                    "capabilities": {
                        "tools": { "listChanged": false }
                    },
                    "_meta": {
                        "io.modelcontextprotocol/serverInfo": {
                            "name": AEGIS_SERVER_NAME,
                            "version": AEGIS_SERVER_VERSION
                        }
                    }
                }
            })),
            // MCP 2025-11-25 / 2024-11-05 stateful handshake
            "initialize" => {
                let requested = req
                    .get("params")
                    .and_then(|p| p.get("protocolVersion"))
                    .and_then(Value::as_str)
                    .unwrap_or("2025-11-25");
                let negotiated = match requested {
                    "2024-11-05" => "2024-11-05",
                    _ => "2025-11-25",
                };
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "protocolVersion": negotiated,
                        "capabilities": {
                            "tools": { "listChanged": false }
                        },
                        "serverInfo": {
                            "name": AEGIS_SERVER_NAME,
                            "version": AEGIS_SERVER_VERSION
                        }
                    }
                }))
            }
            "ping" => Some(json!({
                "jsonrpc": "2.0",
                "id": id_val,
                "result": {}
            })),
            "tools/list" => {
                let tools_json = serde_json::to_value(&self.descriptors)
                    .unwrap_or_else(|_| Value::Array(Vec::new()));
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": {
                        "tools": tools_json
                    }
                }))
            }
            "tools/call" => {
                let Some(params) = req.get("params").and_then(Value::as_object) else {
                    return Some(jsonrpc_error(
                        id_val,
                        -32602,
                        "Invalid params: tools/call requires params object",
                    ));
                };
                let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                    return Some(jsonrpc_error(
                        id_val,
                        -32602,
                        "Invalid params: tools/call requires string 'name'",
                    ));
                };
                let arguments = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let result = self.execute_tool_result(tool_name, &arguments);
                Some(json!({
                    "jsonrpc": "2.0",
                    "id": id_val,
                    "result": result
                }))
            }
            other => Some(jsonrpc_error(
                id_val,
                -32601,
                &format!("Method not found: {other}"),
            )),
        }
    }

    fn execute_tool_result(&self, tool_name: &str, arguments: &Value) -> Value {
        match self.engine.call_tool(tool_name, arguments) {
            Ok(structured) => {
                let text = serde_json::to_string(&structured).unwrap_or_else(|_| "{}".to_owned());
                json!({
                    "content": [{ "type": "text", "text": text }],
                    "structuredContent": structured,
                    "isError": false
                })
            }
            Err(err_msg) => json!({
                "content": [{ "type": "text", "text": err_msg }],
                "isError": true
            }),
        }
    }

    /// Serves newline-delimited MCP JSON-RPC 2.0 over any async reader/writer pair (`stdio`).
    pub async fn serve_io<R, W>(&self, reader: R, mut writer: W) -> Result<(), GuardError>
    where
        R: AsyncBufRead + Unpin,
        W: AsyncWrite + Unpin,
    {
        let mut lines = reader.lines();
        while let Some(line) = lines.next_line().await? {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.len() > MAX_MCP_LINE_BYTES {
                let resp = jsonrpc_error(
                    Value::Null,
                    -32600,
                    "JSON-RPC line exceeds MAX_MCP_LINE_BYTES",
                );
                write_json_line(&mut writer, &resp).await?;
                continue;
            }
            let parsed: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(e) => {
                    let resp = jsonrpc_error(Value::Null, -32700, &format!("Parse error: {e}"));
                    write_json_line(&mut writer, &resp).await?;
                    continue;
                }
            };
            if let Some(response) = self.handle_jsonrpc_value(parsed) {
                write_json_line(&mut writer, &response).await?;
            }
        }
        Ok(())
    }

    /// Serves newline-delimited MCP JSON-RPC 2.0 directly on process `stdin`/`stdout`.
    pub async fn serve_stdio(&self) -> Result<(), GuardError> {
        let stdin = BufReader::new(tokio::io::stdin());
        let stdout = tokio::io::stdout();
        self.serve_io(stdin, stdout).await
    }

    /// Serves dual-era Streamable HTTP (`2025-11-25` + `2026-07-28`) via `mesh_guard::serve_mcp_http`.
    pub async fn serve_http(self: Arc<Self>, config: HttpServerConfig) -> Result<(), GuardError> {
        let listener = bind_mcp_http_listener(&config).await?;
        serve_mcp_http(listener, self, config).await
    }
}

impl HttpJsonRpcHandler for AegisMcpServer {
    fn handle(&self, body: Value) -> BoxFuture<'_, Option<Value>> {
        let resp = self.handle_jsonrpc_value(body);
        Box::pin(async move { resp })
    }
}

impl UpstreamBackend for AegisMcpServer {
    fn server_id(&self) -> &str {
        &self.server_id
    }

    fn protocol_era(&self) -> ProtocolEra {
        self.era
    }

    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolDescriptor>, GuardError>> {
        let tools = self.descriptors.clone();
        Box::pin(async move { Ok(tools) })
    }

    fn call_tool(
        &self,
        raw_tool_name: String,
        arguments: Value,
        _meta: Option<Value>,
    ) -> BoxFuture<'_, Result<Value, GuardError>> {
        let res = self.execute_tool_result(&raw_tool_name, &arguments);
        Box::pin(async move { Ok(res) })
    }

    fn shutdown(&self) -> BoxFuture<'_, Result<(), GuardError>> {
        Box::pin(async move { Ok(()) })
    }
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &mut W,
    value: &Value,
) -> Result<(), GuardError> {
    let mut encoded = serde_json::to_vec(value)?;
    encoded.push(b'\n');
    writer.write_all(&encoded).await?;
    writer.flush().await?;
    Ok(())
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": {
            "code": code,
            "message": message
        }
    })
}
