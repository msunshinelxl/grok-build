//! Real OTLP/HTTP wire test with a loopback Langfuse endpoint, no account needed.
use std::sync::Arc;

use axum::{Router, body::Bytes, http::HeaderMap, routing::post};
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value::Value;
use opentelemetry_proto::tonic::trace::v1::{Span, status::StatusCode};
use prost::Message;
use xai_grok_telemetry::{
    TelemetryCtx, events, external, log_event, session_ctx, with_session_ctx,
};

fn attr<'a>(span: &'a Span, key: &str) -> &'a Value {
    span.attributes
        .iter()
        .find(|a| a.key == key)
        .and_then(|a| a.value.as_ref()?.value.as_ref())
        .unwrap_or_else(|| panic!("missing {key} on {}", span.name))
}

fn finish(outcome: events::Outcome) {
    log_event(events::TurnCompleted {
        outcome,
        duration_ms: 80,
        tool_call_count: 1,
        model_id: "grok-test".into(),
        session_id: Some("session-one".into()),
        cancellation_category: None,
        error_category: None,
        error_code: None,
        error_detail: Some("private-error".into()),
        context_tokens: None,
        turn_tokens: None,
    });
}

#[tokio::test]
async fn langfuse_only_exports_linked_content_free_turns_and_respects_policy() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/langfuse/", listener.local_addr().unwrap());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let app = Router::new().route(
        "/langfuse/api/public/otel/v1/traces",
        post(move |headers: HeaderMap, body: Bytes| async move {
            tx.send((headers, body)).unwrap();
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let cfg = external::ExternalOtelConfig::resolve_with(
        |name| match name {
            "GROK_EXTERNAL_OTEL"
            | "GROK_LANGFUSE_ENABLED"
            | "OTEL_LOG_TOOL_CONTENT"
            | "OTEL_LOG_USER_PROMPTS"
            | "OTEL_LOG_TOOL_DETAILS" => Some("1".into()),
            "LANGFUSE_BASE_URL" => Some(base.clone()),
            "LANGFUSE_PUBLIC_KEY" => Some("public".into()),
            "LANGFUSE_SECRET_KEY" => Some("secret".into()),
            "OTEL_EXPORTER_OTLP_HEADERS" => Some("x-other-token=private-token".into()),
            _ => None,
        },
        None,
    );
    external::init(cfg);
    assert!(external::is_active());
    external::suppress_external_otel_until_settings();
    finish(events::Outcome::Completed);
    external::mark_external_otel_settings_resolved();
    let ctx = TelemetryCtx::new("session-one".into(), Arc::new(tokio::sync::Mutex::new(1)));
    with_session_ctx(ctx, async {
        session_ctx::begin_prompt_id();
        log_event(events::PromptSubmitted {
            prompt_length: 12,
            model_id: "grok-test".into(),
            prompt_text: Some("private-prompt".into()),
            client_identifier: None,
            command_name: None,
            screen_mode: None,
        });
        log_event(events::ModelResponseReceived {
            model_id: "grok-test".into(),
            duration_ms: 42,
            prompt_tokens: Some(11),
            completion_tokens: Some(7),
            cached_prompt_tokens: Some(3),
            reasoning_tokens: None,
            cache_creation_tokens: None,
            context_tokens: None,
            cost_usd_ticks: None,
            stop_reason: None,
        });
        let mut tool = events::completed_for_test("private-server__private-tool", "grok-test");
        tool.parameters = Some(serde_json::json!({"cmd": "private-command"}));
        tool.tool_output = Some("private-output".into());
        log_event(tool);
        finish(events::Outcome::Completed);
        session_ctx::begin_prompt_id();
        log_event(events::ApiError {
            model_id: "grok-test".into(),
            error_category: "timeout".into(),
            status_code: None,
            duration_ms: Some(3),
        });
        finish(events::Outcome::Error);
    })
    .await;

    tokio::task::spawn_blocking(|| {
        external::apply_remote_policy(external::ExternalOtelRemotePolicy {
            force_disable: true,
            lock_content_gates: false,
        });
        finish(events::Outcome::Completed);
        external::shutdown();
    })
    .await
    .unwrap();
    assert!(!external::is_active());
    let mut spans = Vec::new();
    while let Ok((headers, body)) = rx.try_recv() {
        assert_eq!(
            headers.get("content-type").unwrap(),
            "application/x-protobuf"
        );
        assert_eq!(
            headers.get("authorization").unwrap(),
            "Basic cHVibGljOnNlY3JldA=="
        );
        for name in ["x-other-token", "x-xai-token-auth", "x-userid"] {
            assert!(!headers.contains_key(name));
        }
        assert!(!String::from_utf8_lossy(&body).contains("private-"));
        for resource in ExportTraceServiceRequest::decode(body)
            .unwrap()
            .resource_spans
        {
            for scope in resource.scope_spans {
                spans.extend(scope.spans);
            }
        }
    }
    server.abort();
    assert_eq!(spans.len(), 5);
    assert!(
        spans
            .iter()
            .all(|s| attr(s, "langfuse.session.id") == &Value::StringValue("session-one".into()))
    );
    let roots: Vec<_> = spans
        .iter()
        .filter(|s| s.parent_span_id.is_empty())
        .collect();
    assert_eq!(roots.len(), 2);
    let (first, second) = (roots.first().unwrap(), roots.last().unwrap());
    assert_ne!(first.trace_id, second.trace_id);
    let tool = spans.iter().find(|s| s.name == "grok.tool").unwrap();
    assert_eq!(
        attr(tool, "gen_ai.tool.name"),
        &Value::StringValue("mcp_tool".into())
    );
    let model = spans
        .iter()
        .find(|s| s.name == "grok.model" && s.trace_id == first.trace_id)
        .unwrap();
    assert_eq!(
        attr(model, "langfuse.observation.type"),
        &Value::StringValue("generation".into())
    );
    assert_eq!(
        attr(model, "gen_ai.request.model"),
        &Value::StringValue("grok-test".into())
    );
    assert_eq!(
        attr(model, "gen_ai.usage.input_tokens"),
        &Value::IntValue(11)
    );
    assert_eq!(
        attr(model, "gen_ai.usage.output_tokens"),
        &Value::IntValue(7)
    );
    assert_eq!(
        model.end_time_unix_nano - model.start_time_unix_nano,
        42_000_000
    );
    for child in [model, tool] {
        assert_eq!(child.trace_id, first.trace_id);
        assert_eq!(child.parent_span_id, first.span_id);
    }
    let error = spans
        .iter()
        .find(|s| s.parent_span_id == second.span_id)
        .unwrap();
    assert_eq!(error.trace_id, second.trace_id);
    for failed in [error, *second] {
        assert_eq!(
            failed.status.as_ref().unwrap().code,
            StatusCode::Error as i32
        );
    }
}
