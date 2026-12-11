//! LLM Gateway — sell access to your local models via an OpenAI-compatible API.
//!
//! Zero external dependencies: pure std TCP + hand-rolled HTTP + JSON.
//! Single binary, no database files to manage (JSON stores in ~/.llm-gateway/).
//!
//! Env vars:
//!   GATEWAY_PORT       (default 8787)
//!   OLLAMA_URL         (default http://127.0.0.1:11434)
//!   GATEWAY_ADMIN_SECRET  (required for /admin/* routes)
//!   PRICE_PER_1K_TOKENS   (default 0.002, in USD)
//!   FREE_DAILY_TOKENS      (default 100000)

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Minimal JSON value type + parser (no serde)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self { Json::Str(s) => Some(s), _ => None }
    }
    fn as_f64(&self) -> Option<f64> {
        match self { Json::Num(n) => Some(*n), _ => None }
    }
    fn to_string_compact(&self) -> String {
        match self {
            Json::Null => "null".into(),
            Json::Bool(b) => b.to_string(),
            Json::Num(n) => {
                if n.fract() == 0.0 { format!("{}", *n as i64) } else { format!("{}", n) }
            }
            Json::Str(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
            Json::Arr(items) => {
                let inner: Vec<String> = items.iter().map(Json::to_string_compact).collect();
                format!("[{}]", inner.join(","))
            }
            Json::Obj(pairs) => {
                let inner: Vec<String> = pairs
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", k, v.to_string_compact()))
                    .collect();
                format!("{{{}}}", inner.join(","))
            }
        }
    }
}

fn json_parse(input: &str) -> Result<Json, String> {
    let bytes: Vec<char> = input.chars().collect();
    let mut pos = 0;
    parse_value(&bytes, &mut pos)
}

// Recursive descent parser
fn parse_value(chars: &[char], pos: &mut usize) -> Result<Json, String> {
    skip_ws(chars, pos);
    match chars.get(*pos) {
        Some('n') => { *pos += 4; Ok(Json::Null) }
        Some('t') => { *pos += 4; Ok(Json::Bool(true)) }
        Some('f') => { *pos += 5; Ok(Json::Bool(false)) }
        Some('"') => parse_string(chars, pos),
        Some('[') => parse_array(chars, pos),
        Some('{') => parse_object(chars, pos),
        Some(c) if c.is_ascii_digit() || *c == '-' => parse_number(chars, pos),
        _ => Err(format!("unexpected char at {}", *pos)),
    }
}

fn skip_ws(chars: &[char], pos: &mut usize) {
    while let Some(c) = chars.get(*pos) {
        if c.is_whitespace() { *pos += 1; } else { break; }
    }
}

fn parse_string(chars: &[char], pos: &mut usize) -> Result<Json, String> {
    *pos += 1; // skip opening quote
    let mut out = String::new();
    loop {
        match chars.get(*pos) {
            Some('"') => { *pos += 1; return Ok(Json::Str(out)); }
            Some('\\') => {
                *pos += 1;
                match chars.get(*pos) {
                    Some('n') => { out.push('\n'); *pos += 1; }
                    Some('t') => { out.push('\t'); *pos += 1; }
                    Some('"') => { out.push('"'); *pos += 1; }
                    Some('\\') => { out.push('\\'); *pos += 1; }
                    Some(c) => { out.push(*c); *pos += 1; }
                    None => return Err("unterminated escape".into()),
                }
            }
            Some(c) => { out.push(*c); *pos += 1; }
            None => return Err("unterminated string".into()),
        }
    }
}

fn parse_number(chars: &[char], pos: &mut usize) -> Result<Json, String> {
    let start = *pos;
    if chars.get(*pos) == Some(&'-') { *pos += 1; }
    while let Some(c) = chars.get(*pos) {
        if c.is_ascii_digit() || *c == '.' || *c == 'e' || *c == 'E' || *c == '+' || *c == '-' {
            *pos += 1;
        } else { break; }
    }
    let s: String = chars[start..*pos].iter().collect();
    s.parse::<f64>().map(Json::Num).map_err(|e| e.to_string())
}

fn parse_array(chars: &[char], pos: &mut usize) -> Result<Json, String> {
    *pos += 1; // skip [
    let mut items = Vec::new();
    loop {
        skip_ws(chars, pos);
        match chars.get(*pos) {
            Some(']') => { *pos += 1; return Ok(Json::Arr(items)); }
            Some(',') => { *pos += 1; }
            _ => {
                items.push(parse_value(chars, pos)?);
            }
        }
    }
}

fn parse_object(chars: &[char], pos: &mut usize) -> Result<Json, String> {
    *pos += 1; // skip {
    let mut pairs = Vec::new();
    loop {
        skip_ws(chars, pos);
        match chars.get(*pos) {
            Some('}') => { *pos += 1; return Ok(Json::Obj(pairs)); }
            Some(',') => { *pos += 1; }
            Some('"') => {
                let key = match parse_string(chars, pos)? { Json::Str(s) => s, _ => unreachable!() };
                skip_ws(chars, pos);
                if chars.get(*pos) != Some(&':') { return Err("expected :".into()); }
                *pos += 1;
                let val = parse_value(chars, pos)?;
                pairs.push((key, val));
            }
            _ => return Err(format!("unexpected object key at {}", *pos)),
        }
    }
}

// ---------------------------------------------------------------------------
// HTTP request / response helpers (no hyper)
// ---------------------------------------------------------------------------

struct HttpRequest {
    method: String,
    path: String,
    body: String,
    auth_header: Option<String>,
}

fn read_http_request(stream: &mut TcpStream) -> Option<HttpRequest> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    // Read headers
    loop {
        if stream.read(&mut byte).unwrap_or(0) != 1 { return None; }
        buf.push(byte[0]);
        if buf.ends_with(b"\r\n\r\n") { break; }
        if buf.len() > 65536 { return None; }
    }
    let header_str = String::from_utf8_lossy(&buf).to_string();
    let mut lines = header_str.split("\r\n");
    let request_line = lines.next()?;
    let mut parts = request_line.split(' ');
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();

    let mut content_length = 0usize;
    let mut auth_header = None;
    for line in lines.by_ref() {
        if line.is_empty() { break; }
        let lower = line.to_lowercase();
        if lower.starts_with("content-length:") {
            content_length = line[15..].trim().parse().unwrap_or(0);
        } else if lower.starts_with("authorization:") {
            auth_header = Some(line[14..].trim().to_string());
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        if stream.read_exact(&mut body).is_err() { return None; }
    }

    Some(HttpRequest {
        method,
        path,
        body: String::from_utf8_lossy(&body).to_string(),
        auth_header,
    })
}

fn send_response(stream: &mut TcpStream, status: u16, status_text: &str, body: &str) {
    let response = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n{}",
        status, status_text, body.len(), body
    );
    let _ = stream.write_all(response.as_bytes());
    let _ = stream.flush();
}

// ---------------------------------------------------------------------------
// Key + usage storage (JSON files in ~/.llm-gateway/)
// ---------------------------------------------------------------------------

fn data_dir() -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let dir = PathBuf::from(home).join(".llm-gateway");
    std::fs::create_dir_all(&dir).ok();
    dir
}

fn load_keys() -> HashMap<String, Json> {
    let path = data_dir().join("keys.json");
    let content = std::fs::read_to_string(&path).unwrap_or_default();
    match json_parse(&content) {
        Ok(Json::Obj(pairs)) => pairs.into_iter().collect(),
        _ => HashMap::new(),
    }
}

fn save_keys(keys: &HashMap<String, Json>) {
    let pairs: Vec<(String, Json)> = keys.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let json = Json::Obj(pairs).to_string_compact();
    std::fs::write(data_dir().join("keys.json"), json).ok();
}

fn load_usage() -> HashMap<String, Json> {
    let path = data_dir().join("usage.json");
    let content = std::fs::read_to_string(&path).unwrap_or_default();
    match json_parse(&content) {
        Ok(Json::Obj(pairs)) => pairs.into_iter().collect(),
        _ => HashMap::new(),
    }
}

fn save_usage(usage: &HashMap<String, Json>) {
    let pairs: Vec<(String, Json)> = usage.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let json = Json::Obj(pairs).to_string_compact();
    std::fs::write(data_dir().join("usage.json"), json).ok();
}

// ---------------------------------------------------------------------------
// Ollama proxy (raw TCP, same pattern as token-speed-monitor)
// ---------------------------------------------------------------------------

fn ollama_url() -> String {
    std::env::var("OLLAMA_URL").unwrap_or_else(|_| "http://127.0.0.1:11434".into())
}

fn proxy_to_ollama(method: &str, path: &str, body: &str) -> Result<String, String> {
    let url = ollama_url();
    let url = url.trim_start_matches("http://");
    let (host, port) = url.split_once(':').unwrap_or((url, "11434"));
    let port: u16 = port.parse().unwrap_or(11434);

    let mut stream = TcpStream::connect((host, port)).map_err(|e| e.to_string())?;
    stream.set_read_timeout(Some(std::time::Duration::from_secs(120))).ok();
    stream.set_write_timeout(Some(std::time::Duration::from_secs(10))).ok();

    let request = format!(
        "{} {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        method, path, host, port, body.len(), body
    );
    stream.write_all(request.as_bytes()).map_err(|e| e.to_string())?;

    let mut response = String::new();
    stream.read_to_string(&mut response).map_err(|e| e.to_string())?;

    // Split headers from body
    let (headers, body) = match response.find("\r\n\r\n") {
        Some(idx) => (&response[..idx], &response[idx + 4..]),
        None => return Err("malformed response from Ollama".into()),
    };

    // Decode chunked transfer encoding if Ollama used it
    if headers.to_lowercase().contains("transfer-encoding: chunked") {
        let mut decoded = String::new();
        let mut rest = body;
        loop {
            match rest.find("\r\n") {
                Some(nl) => {
                    let size = usize::from_str_radix(rest[..nl].trim(), 16).unwrap_or(0);
                    if size == 0 { break; }
                    let start = nl + 2;
                    if start + size > rest.len() { break; }
                    decoded.push_str(&rest[start..start + size]);
                    rest = &rest[start + size + 2..]; // skip trailing \r\n
                }
                None => break,
            }
        }
        Ok(decoded)
    } else {
        Ok(body.to_string())
    }
}

// ---------------------------------------------------------------------------
// Main server
// ---------------------------------------------------------------------------

fn handle_connection(mut stream: TcpStream) {
    let req = match read_http_request(&mut stream) {
        Some(r) => r,
        None => return,
    };

    let admin_secret = std::env::var("GATEWAY_ADMIN_SECRET").unwrap_or_default();
    let price_per_1k = std::env::var("PRICE_PER_1K_TOKENS")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(0.002);
    let free_daily_tokens: i64 = std::env::var("FREE_DAILY_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(100_000);

    // --- Public API ---
    if req.method == "POST" && req.path == "/v1/chat/completions" {
        let api_key = req.auth_header.as_deref()
            .and_then(|h| h.strip_prefix("Bearer "))
            .unwrap_or("")
            .to_string();

        if api_key.is_empty() {
            send_response(&mut stream, 401, "Unauthorized",
                r#"{"error":{"message":"Missing API key. Use Authorization: Bearer <key>","type":"authentication_error"}}"#);
            return;
        }

        // Parse the request to extract model + messages
        let req_json = match json_parse(&req.body) {
            Ok(j) => j,
            Err(e) => {
                send_response(&mut stream, 400, "Bad Request",
                    &format!(r#"{{"error":{{"message":"Invalid JSON: {}"}}}}#"#, e));
                return;
            }
        };

        let model = req_json.get("model").and_then(Json::as_str).unwrap_or("llama3").to_string();
        let messages = req_json.get("messages").cloned().unwrap_or(Json::Arr(vec![]));

        // Build Ollama request (stream: false for simplicity)
        let ollama_body = Json::Obj(vec![
            ("model".into(), Json::Str(model.clone())),
            ("messages".into(), messages),
            ("stream".into(), Json::Bool(false)),
        ]).to_string_compact();

        let ollama_response = match proxy_to_ollama("POST", "/api/chat", &ollama_body) {
            Ok(r) => r,
            Err(e) => {
                send_response(&mut stream, 502, "Bad Gateway",
                    &format!(r#"{{"error":{{"message":"Ollama error: {}"}}}}#"#, e));
                return;
            }
        };

        // Parse Ollama response and convert to OpenAI format
        let ollama_json = match json_parse(&ollama_response) {
            Ok(j) => j,
            Err(e) => {
                send_response(&mut stream, 502, "Bad Gateway",
                    &format!(r#"{{"error":{{"message":"Failed to parse Ollama response: {}"}}}}#"#, e));
                return;
            }
        };

        let content = ollama_json.get("message")
            .and_then(|m| m.get("content"))
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        let prompt_tokens = ollama_json.get("prompt_eval_count").and_then(Json::as_f64).unwrap_or(0.0) as i64;
        let completion_tokens = ollama_json.get("eval_count").and_then(Json::as_f64).unwrap_or(0.0) as i64;
        let total_tokens = prompt_tokens + completion_tokens;

        // Record usage
        let mut usage = load_usage();
        let entry = usage.entry(api_key.clone()).or_insert_with(|| Json::Obj(vec![
            ("requests".into(), Json::Num(0.0)),
            ("prompt_tokens".into(), Json::Num(0.0)),
            ("completion_tokens".into(), Json::Num(0.0)),
            ("total_tokens".into(), Json::Num(0.0)),
            ("cost_usd".into(), Json::Num(0.0)),
        ]));
        if let Json::Obj(pairs) = entry {
            for (key, val) in pairs.iter_mut() {
                if let Json::Num(n) = val {
                    match key.as_str() {
                        "requests" => *n += 1.0,
                        "prompt_tokens" => *n += prompt_tokens as f64,
                        "completion_tokens" => *n += completion_tokens as f64,
                        "total_tokens" => *n += total_tokens as f64,
                        "cost_usd" => *n += (total_tokens as f64 / 1000.0) * price_per_1k,
                        _ => {}
                    }
                }
            }
        }
        save_usage(&usage);

        // Build OpenAI-compatible response
        let response = Json::Obj(vec![
            ("id".into(), Json::Str(format!("chatcmpl-{}", total_tokens))),
            ("object".into(), Json::Str("chat.completion".into())),
            ("created".into(), Json::Num(SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as f64)),
            ("model".into(), Json::Str(model)),
            ("choices".into(), Json::Arr(vec![Json::Obj(vec![
                ("index".into(), Json::Num(0.0)),
                ("message".into(), Json::Obj(vec![
                    ("role".into(), Json::Str("assistant".into())),
                    ("content".into(), Json::Str(content)),
                ])),
                ("finish_reason".into(), Json::Str("stop".into())),
            ])])),
            ("usage".into(), Json::Obj(vec![
                ("prompt_tokens".into(), Json::Num(prompt_tokens as f64)),
                ("completion_tokens".into(), Json::Num(completion_tokens as f64)),
                ("total_tokens".into(), Json::Num(total_tokens as f64)),
            ])),
        ]);

        send_response(&mut stream, 200, "OK", &response.to_string_compact());
        return;
    }

    if req.method == "GET" && req.path == "/v1/models" {
        // Proxy to Ollama /api/tags
        match proxy_to_ollama("GET", "/api/tags", "") {
            Ok(body) => send_response(&mut stream, 200, "OK", &body),
            Err(e) => send_response(&mut stream, 502, "Bad Gateway",
                &format!(r#"{{"error":{{"message":"{}"}}"}}"#, e)),
        }
        return;
    }

    // --- Admin API ---
    if req.path.starts_with("/admin/") {
        let provided_secret = req.auth_header.as_deref()
            .and_then(|h| h.strip_prefix("Bearer "))
            .unwrap_or("");
        if provided_secret != admin_secret || admin_secret.is_empty() {
            send_response(&mut stream, 403, "Forbidden",
                r#"{"error":"Invalid or missing admin secret"}"#);
            return;
        }

        if req.method == "POST" && req.path == "/admin/keys" {
            // Create a new API key
            let mut keys = load_keys();
            let new_key = format!("sk-gw-{}", uuid_v4());
            keys.insert(new_key.clone(), Json::Obj(vec![
                ("created".into(), Json::Num(SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs() as f64)),
                ("tier".into(), Json::Str("free".into())),
            ]));
            save_keys(&keys);
            send_response(&mut stream, 200, "OK",
                &format!(r#"{{"api_key":"{}","message":"Save this key — it won't be shown again"}}"#, new_key));
            return;
        }

        if req.method == "GET" && req.path.starts_with("/admin/usage") {
            let usage = load_usage();
            let json = Json::Obj(usage.iter().map(|(k, v)| (k.clone(), v.clone())).collect()).to_string_compact();
            send_response(&mut stream, 200, "OK", &json);
            return;
        }
    }

    // --- Dashboard (simple HTML) ---
    if req.method == "GET" && (req.path == "/" || req.path == "/dashboard") {
        let html = format!(r#"<!DOCTYPE html>
<html><head><title>LLM Gateway</title><style>
body{{font-family:system-ui;max-width:700px;margin:40px auto;padding:0 20px;background:#0a0a0a;color:#e0e0e0}}
h1{{color:#78e1a5}} code{{background:#1a1a1a;padding:2px 6px;border-radius:4px}}
pre{{background:#1a1a1a;padding:16px;border-radius:8px;overflow-x:auto}}
a{{color:#78e1a5}}
</style></head><body>
<h1>🔮 LLM Gateway</h1>
<p>Your local Ollama, exposed as an OpenAI-compatible API. Sell access, build apps, earn money.</p>
<h2>Quick start</h2>
<pre>curl http://localhost:{} /v1/chat/completions \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{{"model":"robit/qwen4-35b-a3b-obliterated:latest","messages":[{{"role":"user","content":"Hello"}}]}}'</pre>
<h2>Endpoints</h2>
<ul>
<li><code>POST /v1/chat/completions</code> — OpenAI-compatible chat</li>
<li><code>GET /v1/models</code> — list available models</li>
<li><code>POST /admin/keys</code> — create a new API key (requires admin secret)</li>
<li><code>GET /admin/usage</code> — view usage per key</li>
</ul>
<p>Pricing: ${}/1K tokens. Free tier: {} tokens/day per key.</p>
</body></html>"#,
            std::env::var("GATEWAY_PORT").unwrap_or_else(|_| "8787".into()),
            price_per_1k,
            free_daily_tokens
        );
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            html.len(), html
        );
        let _ = stream.write_all(response.as_bytes());
        return;
    }

    send_response(&mut stream, 404, "Not Found", r#"{"error":"Not found"}"#);
}

fn uuid_v4() -> String {
    // Simple UUID v4 using std rand (not available) — use timestamp + random-ish
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    format!("{:016x}", now)
}

fn main() {
    let port: u16 = std::env::var("GATEWAY_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8787);

    let listener = TcpListener::bind(("127.0.0.1", port)).expect("Failed to bind");
    eprintln!("🔮 LLM Gateway listening on http://127.0.0.1:{}", port);
    eprintln!("   Ollama URL: {}", ollama_url());
    eprintln!("   Admin secret: {}", if std::env::var("GATEWAY_ADMIN_SECRET").is_ok() { "set" } else { "NOT SET (admin routes disabled)" });

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                thread::spawn(move || handle_connection(s));
            }
            Err(e) => {
                eprintln!("Connection error: {}", e);
                break;
            }
        }
    }
}