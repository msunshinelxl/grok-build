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
            let mut body = json!({
                "environment": attr("langfuse.environment"),
                "metadata": {
                    "parentTraceId": attr("langfuse.trace.metadata.parent_trace_id"),
                    "outcome": attr("grok.outcome"),
                    "turn": number("grok.turn.number"),
                    "type": attr("langfuse.observation.type"),
                    "statusCode": number("http.response.status_code"),
                    "error": attr("error.type"),
                }
            });
            let kind = if span.parent_span_id == SpanId::INVALID {
                body["id"] = json!(trace_id);
                body["timestamp"] = json!(start);
                body["name"] = json!(attr("langfuse.trace.name"));
                body["sessionId"] = json!(attr("langfuse.session.id"));
                body["input"] = json!(attr("langfuse.trace.input"));
                body["output"] = json!(attr("langfuse.trace.output"));
                "trace-create"
            } else {
                body["id"] = json!(span.span_context.span_id().to_string());
                body["traceId"] = json!(trace_id);
                body["name"] = json!(span.name);
                body["startTime"] = json!(start);
                body["endTime"] = json!(end);
                body["input"] = json!(attr("langfuse.observation.input"));
                body["output"] = json!(attr("langfuse.observation.output"));
                if matches!(span.status, Status::Error { .. }) {
                    body["level"] = json!("ERROR");
                    body["statusMessage"] = json!(
                        attr("langfuse.observation.status_message").or_else(|| attr("error.type"))
                    );
                }
                if attr("langfuse.observation.type").as_deref() == Some("generation") {
                    body["model"] = json!(attr("gen_ai.request.model"));
                    let mut usage = serde_json::Map::new();
                    for (name, key) in [
                        ("input", "gen_ai.usage.input_tokens"),
                        ("output", "gen_ai.usage.output_tokens"),
                    ] {
                        if let Some(value) = number(key) {
                            usage.insert(name.into(), json!(value));
                        }
                    }
                    if !usage.is_empty() {
                        body["usageDetails"] = Value::Object(usage);
                    }
                    if let Some(cost) = attr("langfuse.observation.cost_details") {
                        body["costDetails"] = serde_json::from_str(&cost).unwrap_or(Value::Null);
                    }
                    "generation-create"
                } else {
                    "span-create"
                }
            };
            if let Value::Object(fields) = &mut body {
                fields.retain(|_, v| !v.is_null());
            }
            json!({
                "id": uuid::Uuid::new_v4().to_string(), "timestamp": end,
                "type": kind, "body": body
            })
        })
        .collect();
    json!({"batch": events})
}
