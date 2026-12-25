//! The clock wire's length-prefixed JSON frames, for scripted authorities.

use serde_json::Value;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
};

pub async fn read_frame(sock: &mut TcpStream) -> Value {
    let mut body = vec![0; sock.read_u32().await.unwrap() as usize];
    sock.read_exact(&mut body).await.unwrap();
    serde_json::from_slice(&body).unwrap()
}

pub async fn write_frame(sock: &mut TcpStream, message: Value) {
    let body = message.to_string();
    sock.write_u32(body.len() as u32).await.unwrap();
    sock.write_all(body.as_bytes()).await.unwrap();
}

/// Refuse the bind on `probe`, the router's second connection, as the clock
/// does while the first is bound.
#[allow(dead_code)]
pub async fn refuse_bind(probe: &mut TcpStream) {
    read_frame(probe).await;
    let refused = serde_json::json!({"kind": "REFUSED", "error": "KeyError",
        "reason": "router is already bound", "table": null});
    write_frame(probe, refused).await;
}
