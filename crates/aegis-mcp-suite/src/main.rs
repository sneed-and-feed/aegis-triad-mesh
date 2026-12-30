#![forbid(unsafe_code)]

//! CLI entrypoint for `aegis-mcp-suite` (dual-era MCP `2025-11-25` stdio & `2026-07-28` HTTP).

use std::net::SocketAddr;
use std::sync::Arc;

use aegis_mcp_suite::{AEGIS_DEFAULT_SERVER_ID, AegisMcpServer};
use clap::Parser;
use mesh_guard::{HttpSecurityConfig, HttpServerConfig};

#[derive(Debug, Parser)]
#[command(
    name = "aegis-mcp-suite",
    version,
    about = "Deterministic 13-tool Triad/Stylo/LOB MCP server (2025-11-25 stdio & 2026-07-28 Streamable HTTP)"
)]
struct Cli {
    /// Serve Streamable HTTP on this loopback socket address (e.g. 127.0.0.1:8787) instead of stdio.
    #[arg(long)]
    http_listen: Option<SocketAddr>,

    /// Optional shared Bearer token required on Streamable HTTP requests.
    #[arg(long)]
    bearer_token: Option<String>,

    /// Enforce pure 2026-07-28 stateless mode when serving Streamable HTTP.
    #[arg(long, default_value_t = false)]
    stateless_2026: bool,

    /// Server identifier used when printing an `McpLockfile`.
    #[arg(long, default_value = AEGIS_DEFAULT_SERVER_ID)]
    server_id: String,

    /// Print the canonical `McpLockfile` JSON to stdout and exit without serving.
    #[arg(long, default_value_t = false)]
    print_lockfile: bool,
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();
    let server = Arc::new(AegisMcpServer::new(&cli.server_id));

    if cli.print_lockfile {
        match server.build_lockfile(&cli.server_id) {
            Ok(lf) => match serde_json::to_string_pretty(&lf) {
                Ok(json_str) => {
                    println!("{json_str}");
                    return;
                }
                Err(e) => {
                    eprintln!("failed to serialize lockfile: {e}");
                    std::process::exit(1);
                }
            },
            Err(e) => {
                eprintln!("failed to build lockfile: {e}");
                std::process::exit(1);
            }
        }
    }

    if let Some(bind_addr) = cli.http_listen {
        let cfg = HttpServerConfig {
            bind_addr,
            security: HttpSecurityConfig {
                bearer_token: cli.bearer_token,
                stateless_only_2026: cli.stateless_2026,
                ..HttpSecurityConfig::default()
            },
            ..HttpServerConfig::default()
        };
        if let Err(e) = server.serve_http(cfg).await {
            eprintln!("aegis-mcp-suite HTTP server error: {e}");
            std::process::exit(1);
        }
    } else if let Err(e) = server.serve_stdio().await {
        eprintln!("aegis-mcp-suite stdio server error: {e}");
        std::process::exit(1);
    }
}
