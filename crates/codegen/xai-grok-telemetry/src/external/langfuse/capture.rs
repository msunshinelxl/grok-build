//! Independent, default-off content permissions. They never enable OTEL logs.

use opentelemetry::KeyValue;
use opentelemetry_sdk::trace::SpanData;
use serde_json::Value;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Capture {
    pub input: bool,
    pub output: bool,
    pub tools: bool,
    pub http: bool,
    pub input_limit: usize,
    pub output_limit: usize,
    pub http_limit: usize,
}

impl Capture {
    pub fn resolve(getenv: impl Fn(&str) -> Option<String>) -> Self {
        let limit = |key, default| {
            getenv(key)
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(default)
                .min(262_144)
        };
        Self {
            input: super::enabled(getenv("GROK_LANGFUSE_CAPTURE_INPUT")),
            output: super::enabled(getenv("GROK_LANGFUSE_CAPTURE_OUTPUT")),
            tools: super::enabled(getenv("GROK_LANGFUSE_CAPTURE_TOOLS")),
            http: super::enabled(getenv("GROK_LANGFUSE_CAPTURE_HTTP")),
            input_limit: limit("GROK_LANGFUSE_MAX_INPUT_BYTES", 65536),
            output_limit: limit("GROK_LANGFUSE_MAX_OUTPUT_BYTES", 131072),
            http_limit: limit("GROK_LANGFUSE_MAX_HTTP_BODY_BYTES", 262144),
        }
    }
}

pub(super) fn text(raw: &str, limit: usize) -> String {
    if raw.trim_start().starts_with(['{', '['])
        && let Ok(value) = serde_json::from_str(raw)
    {
        return json(value, limit);
    }
    scrub(raw, limit)
}

fn scrub(raw: &str, limit: usize) -> String {
    // Scrub before truncating, otherwise a secret spanning the limit can escape.
    let mut clean = crate::redact_common::redact_to_owned(raw);
    clean.truncate(clean.floor_char_boundary(limit));
    clean
}

fn mask(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            // Responses and Messages can put reasoning in a generic "delta" or
            // "text" field; only its enclosing event identifies this content.
            if fields
                .get("type")
                .and_then(Value::as_str)
                .is_some_and(|ty| ty.contains("reasoning") || ty.contains("thinking"))
            {
                *value = Value::String("[REDACTED]".into());
                return;
            }
            for (name, child) in fields.iter_mut() {
                let key = name.to_ascii_lowercase().replace(['-', '_'], "");
                if [
                    "password",
                    "secret",
                    "apikey",
                    "token",
                    "authorization",
                    "cookie",
                    "privatekey",
                    "reasoning",
                    "reasoningcontent",
                    "reasoningtext",
                    "thinking",
                ]
                .iter()
                .any(|suffix| key.ends_with(suffix))
                {
                    *child = Value::String("[REDACTED]".into());
                } else {
                    mask(child);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(mask),
        _ => {}
    }
}

pub(super) fn json(mut value: Value, limit: usize) -> String {
    mask(&mut value);
    scrub(&value.to_string(), limit)
}

/// Do not export fragments of a credential or malformed JSON on interrupted streams.
pub(super) fn body(bytes: &[u8], limit: usize) -> Option<String> {
    let raw = std::str::from_utf8(bytes).ok()?.trim();
    if let Ok(value) = serde_json::from_str(raw) {
        return Some(json(value, limit));
    }
    let mut result = String::new();
    for line in raw.lines().filter_map(|s| s.strip_prefix("data:")) {
        let line = line.trim();
        if line == "[DONE]" || line.is_empty() {
            continue;
        }
        let mut event = serde_json::from_str(line).ok()?;
        mask(&mut event);
        result.push_str("data: ");
        result.push_str(&event.to_string());
        result.push('\n');
    }
    (!result.is_empty()).then(|| text(&result, limit))
}

/// A remote lock applies to already queued content, including names derived from it.
pub(super) fn remove_content(span: &mut SpanData) {
    let tool = span.name.starts_with("tool:");
    if tool {
        span.name = "grok.tool".into();
    }
    span.attributes.retain(|kv| {
        !matches!(
            kv.key.as_str(),
            "langfuse.trace.name"
                | "langfuse.trace.input"
                | "langfuse.trace.output"
                | "langfuse.observation.input"
                | "langfuse.observation.output"
                | "langfuse.observation.status_message"
                | "gen_ai.tool.name"
                | "grok.agent.name"
        )
    });
    span.attributes
        .push(KeyValue::new("langfuse.trace.name", "grok.turn"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_nested_json_and_never_returns_incomplete_sse() {
        let data = b"data: {\"args\":[{\"api_key\":\"private\"}]}\n\ndata: [DONE]\n";
        assert!(!body(data, 1000).unwrap().contains("private"));
        let delta = br#"data: {"type":"response.reasoning_text.delta","delta":"private"}"#;
        assert!(!body(delta, 1000).unwrap().contains("private"));
        assert!(!text(r#"{"accessToken":"private"}"#, 1000).contains("private"));
        assert!(body(b"data: {\"secret\":\"abc", 1000).is_none());
        assert_eq!(text("你好世界", 5), "你");
        assert!(!text("sk-CANARYabcdefghij1234567890", 12).contains("CANARY"));
    }
}
