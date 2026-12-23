//! Separate binary: the external telemetry registry is intentionally one-shot.
use std::sync::Arc;

use axum::{Router, body::Bytes, routing::post};
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::tonic::common::v1::any_value::Value;
use opentelemetry_proto::tonic::trace::v1::{Span, status::StatusCode};
use xai_grok_telemetry::external::{self, langfuse};
use xai_grok_telemetry::{TelemetryCtx, events, session_ctx, with_session_ctx};

fn context(id: &str) -> TelemetryCtx {
    TelemetryCtx::new(id.to_string(), Arc::new(tokio::sync::Mutex::new(0)))
}

fn attr<'a>(s: &'a Span, key: &str) -> &'a str {
    s.attributes
        .iter()
        .find_map(|v| match &v.value.as_ref()?.value {
            Some(Value::StringValue(text)) if v.key == key => Some(text.as_str()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing {key} on {}", s.name))
}

#[tokio::test]
async fn captures_turn_children_retries_and_queued_policy_lock() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let app = Router::new().route(
        "/api/public/otel/v1/traces",
        post(move |body: Bytes| async move {
            tx.send(body).unwrap();
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut config = external::ExternalOtelConfig::resolve_with(
        |name| match name {
            "LANGFUSE_BASE_URL" => Some(base.clone()),
            "LANGFUSE_PUBLIC_KEY" | "LANGFUSE_SECRET_KEY" => Some("test".into()),
            "LANGFUSE_ENVIRONMENT" => Some("development".into()),
            "GROK_LANGFUSE_MAX_HTTP_BODY_BYTES" => Some("128".into()),
            "GROK_LANGFUSE_BATCH_INTERVAL_MS" => Some("60000".into()),
            _ => None,
        },
        None,
    )
    .unwrap();
    // No master, Langfuse or capture switches. Even the legacy internal
    // OTLP fallback must not suppress the dedicated Langfuse transport.
    config.internal_pipeline_consumed_otel_vars = true;
    external::init(Some(config));
    assert!(external::is_active());
    assert!(!external::logs_active());
    with_session_ctx(context("root"), async {
        session_ctx::begin_prompt_id();
        let root = langfuse::Turn::start("root", 1, "Fix the parser\nMore context").unwrap();
        let observer = langfuse::observer().unwrap();
        let mut request = observer.start(
            "POST",
            "/v1/responses?key=private-query",
            Some(br#"{"model":"test","password":"private-password"}"#),
        );
        request.headers(429);
        request.chunk(br#"{"error":"retry"}"#);
        request.finish(Some("http_status"));
        drop(request);
        let mut retry = observer.start("POST", "/v1/responses", Some(&[b'x'; 129]));
        retry.headers(200);
        retry.chunk(b"data: {\"output");
        retry.chunk(b"\":\"answer\"}\n\ndata: [DONE]\n");
        retry.finish(None);
        let mut abandoned = observer.start("POST", "/v1/messages", None);
        abandoned.chunk(&[b'y'; 129]);
        drop(abandoned);
        let mut tool = events::completed_for_test("docs__search", "test");
        tool.parameters = Some(serde_json::json!({"query": "parser", "api_key":"private-key"}));
        tool.tool_output = Some("tool result sk-CANARYabcdefghij1234567890".into());
        tool.outcome = xai_grok_session_events::types::ToolOutcome::Error;
        tool.error_message = Some("request failed sk-CANARYabcdefghij1234567890".into());
        langfuse::record_tool(&tool);
        let _guard = langfuse::register_child("worker", "root", "reviewer");
        // A background child can start its own turn even after its parent finishes.
        root.finish(events::Outcome::Completed, "test", Some("Fixed"));
        assert!(langfuse::observer().is_none());
        with_session_ctx(context("worker"), async {
            session_ctx::begin_prompt_id();
            let child = langfuse::Turn::start("worker", 1, "Review").unwrap();
            let _nested = langfuse::register_child("fetcher", "worker", "agentic_fetch");
            with_session_ctx(context("fetcher"), async {
                session_ctx::begin_prompt_id();
                let fetch = langfuse::Turn::start("fetcher", 1, "Fetch").unwrap();
                fetch.finish(events::Outcome::Cancelled, "test", None);
            })
            .await;
            child.finish(events::Outcome::Completed, "test", Some("Looks good"));
        })
        .await;
    })
    .await;
    tokio::task::spawn_blocking(external::flush).await.unwrap();
    let body = rx.try_recv().unwrap();
    for forbidden in ["private-", "CANARY", "xxxxxx", "yyyyyy"] {
        assert!(!String::from_utf8_lossy(&body).contains(forbidden));
    }
    let spans: Vec<_> = serde_json::from_slice::<ExportTraceServiceRequest>(&body)
        .unwrap()
        .resource_spans
        .into_iter()
        .flat_map(|r| r.scope_spans)
        .flat_map(|s| s.spans)
        .collect();
    assert_eq!(spans.len(), 10);
    for span in &spans {
        assert_eq!(attr(span, "langfuse.session.id"), "root");
        assert_eq!(attr(span, "langfuse.environment"), "development");
    }
    let agent = spans.iter().find(|s| s.name == "agent").unwrap();
    let root = spans
        .iter()
        .find(|s| s.span_id == agent.parent_span_id)
        .unwrap();
    assert_eq!(attr(root, "langfuse.trace.name"), "Fix the parser");
    assert_eq!(
        attr(root, "langfuse.trace.input"),
        "Fix the parser\nMore context"
    );
    assert_eq!(attr(root, "langfuse.trace.output"), "Fixed");
    assert_eq!(attr(agent, "langfuse.observation.output"), "Fixed");
    let subagent = |name| {
        spans
            .iter()
            .find(|s| s.name == "subagent" && attr(s, "grok.agent.name") == name)
            .unwrap()
    };
    let child = subagent("reviewer");
    let fetch = subagent("agentic_fetch");
    assert_ne!(child.trace_id, fetch.trace_id);
    assert_eq!(
        attr(fetch, "langfuse.trace.metadata.parent_trace_id"),
        uuid::Uuid::from_slice(&child.trace_id)
            .unwrap()
            .simple()
            .to_string()
    );
    assert_ne!(child.trace_id, root.trace_id);
    let parent_trace = uuid::Uuid::from_slice(&root.trace_id)
        .unwrap()
        .simple()
        .to_string();
    assert_eq!(
        attr(child, "langfuse.trace.metadata.parent_trace_id"),
        parent_trace
    );
    let tool = spans
        .iter()
        .find(|s| s.name == "tool:docs__search")
        .unwrap();
    assert!(attr(tool, "langfuse.observation.input").contains("parser"));
    assert!(attr(tool, "langfuse.observation.output").contains("tool result"));
    assert!(attr(tool, "langfuse.observation.status_message").contains("request failed"));
    assert_eq!(tool.status.as_ref().unwrap().code, StatusCode::Error as i32);
    let attempts: Vec<_> = spans
        .iter()
        .filter(|s| s.name == "http:POST /v1/responses")
        .collect();
    assert_eq!(attempts.len(), 2);
    assert_eq!(
        attempts[0].status.as_ref().unwrap().code,
        StatusCode::Error as i32
    );
    assert!(attr(attempts[0], "langfuse.observation.input").contains("model"));
    assert!(attr(attempts[1], "langfuse.observation.output").contains("answer"));
    let cancelled = spans
        .iter()
        .find(|s| s.name == "http:POST /v1/messages")
        .unwrap();
    assert_eq!(attr(cancelled, "error.type"), "cancelled");
    for span in [tool, attempts[0], attempts[1], cancelled] {
        assert_eq!(span.parent_span_id, root.span_id);
    }

    // A fleet lock arriving after queueing must also scrub the dynamic names.
    with_session_ctx(context("root"), async {
        session_ctx::begin_prompt_id();
        let turn = langfuse::Turn::start("root", 2, "private-title").unwrap();
        langfuse::record_tool(&events::completed_for_test("private-tool", "test"));
        turn.finish(events::Outcome::Cancelled, "test", Some("private-answer"));
    })
    .await;
    external::apply_remote_policy(external::ExternalOtelRemotePolicy {
        lock_content_gates: true,
        force_disable: false,
    });
    tokio::task::spawn_blocking(external::shutdown)
        .await
        .unwrap();
    let body = rx.try_recv().unwrap();
    assert!(!String::from_utf8_lossy(&body).contains("private-"));
    server.abort();
}
