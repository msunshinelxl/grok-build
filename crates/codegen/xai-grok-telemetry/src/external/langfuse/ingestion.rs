//! Explicit compatibility mode for installations predating Langfuse OTLP.
//! Uses the same scrubbed spans as OTLP. Never retry against another protocol.

use chrono::{DateTime, Utc};
use opentelemetry::trace::{SpanId, Status};
use opentelemetry_sdk::trace::SpanData;
use serde_json::{Value, json};

pub(super) fn batch(spans: &[SpanData]) -> Value {
    let events: Vec<_> = spans
        .iter()
        .map(|span| {
            let attr = |key| {
                span.attributes
                    .iter()
                    .find(|kv| kv.key.as_str() == key)
                    .map(|kv| kv.value.as_str())
            };
            let number = |key| attr(key).and_then(|s| s.parse::<i64>().ok());
            let start = DateTime::<Utc>::from(span.start_time).to_rfc3339();
            let end = DateTime::<Utc>::from(span.end_time).to_rfc3339();
            let trace_id = span.span_context.trace_id().to_string();
            let mut body = serde_json::Map::new();
            let mut put = |key: &str, value: Value| {
                if !value.is_null() {
                    body.insert(key.to_owned(), value);
                }
            };
            put("environment", json!(attr("langfuse.environment")));
            put(
                "metadata",
                json!({
                    "parentTraceId": attr("langfuse.trace.metadata.parent_trace_id"),
                    "outcome": attr("grok.outcome"),
                    "turn": number("grok.turn.number"),
                    "type": attr("langfuse.observation.type"),
                    "statusCode": number("http.response.status_code"),
                    "error": attr("error.type"),
                }),
            );
            let kind = if span.parent_span_id == SpanId::INVALID {
                put("id", json!(trace_id));
                put("timestamp", json!(start));
                put("name", json!(attr("langfuse.trace.name")));
                put("sessionId", json!(attr("langfuse.session.id")));
                put("input", json!(attr("langfuse.trace.input")));
                put("output", json!(attr("langfuse.trace.output")));
                "trace-create"
            } else {
                put("id", json!(span.span_context.span_id().to_string()));
                put("traceId", json!(trace_id));
                put("name", json!(span.name));
                put("startTime", json!(start));
                put("endTime", json!(end));
                put("input", json!(attr("langfuse.observation.input")));
                put("output", json!(attr("langfuse.observation.output")));
                if matches!(span.status, Status::Error { .. }) {
                    put("level", json!("ERROR"));
                    put(
                        "statusMessage",
                        json!(
                            attr("langfuse.observation.status_message")
                                .or_else(|| attr("error.type"))
                        ),
                    );
                }
                if attr("langfuse.observation.type").as_deref() == Some("generation") {
                    put("model", json!(attr("gen_ai.request.model")));
                    for (name, key) in [
                        ("usageDetails", "langfuse.observation.usage_details"),
                        ("costDetails", "langfuse.observation.cost_details"),
                    ] {
                        if let Some(value) = attr(key).and_then(|v| serde_json::from_str(&v).ok()) {
                            put(name, value);
                        }
                    }
                    "generation-create"
                } else {
                    "span-create"
                }
            };
            json!({
                "id": uuid::Uuid::new_v4().to_string(), "timestamp": end,
                "type": kind, "body": body
            })
        })
        .collect();
    json!({"batch": events})
}
