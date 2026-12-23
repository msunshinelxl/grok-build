//! Metadata-only Langfuse traces. This processor never sees internal spans,
//! global OTEL context, gated log fields, or the application's auth provider.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, SystemTime};

use base64::Engine as _;
use http::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use opentelemetry::trace::{
    SpanContext, SpanId, SpanKind, Status, TraceFlags, TraceId, TraceState,
};
use opentelemetry::{InstrumentationScope, KeyValue};
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_proto::transform::common::tonic::ResourceAttributesWithSchema;
use opentelemetry_proto::transform::trace::tonic::group_spans_by_resource_and_scope;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::{OTelSdkError, OTelSdkResult};
use opentelemetry_sdk::trace::{BatchSpanProcessor, SpanData, SpanExporter};
use prost::Message as _;
use reqwest::Url;
use uuid::Uuid;

use super::redact::ExportHealth;
use super::schema::{
    AttrValue, ExternalEventName as Event, ExternalKey as Key, ExternalRecord, SCOPE_NAME,
};
use crate::session_ctx::ExternalCtxSnapshot;

#[derive(Clone, Debug)]
pub(super) struct Config {
    endpoint: Url,
    authorization: HeaderValue,
}

impl Config {
    pub(super) fn resolve(getenv: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let mut endpoint = Url::parse(getenv("LANGFUSE_BASE_URL")?.trim()).ok()?;
        let host = endpoint.host_str()?;
        let local = host == "localhost"
            || host
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback());
        if !(endpoint.scheme() == "https" || (endpoint.scheme() == "http" && local))
            || !endpoint.username().is_empty()
            || endpoint.password().is_some()
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
        {
            return None;
        }
        endpoint
            .path_segments_mut()
            .ok()?
            .pop_if_empty()
            .extend(["api", "public", "otel", "v1", "traces"]);
        let public = getenv("LANGFUSE_PUBLIC_KEY")?;
        let secret = getenv("LANGFUSE_SECRET_KEY")?;
        let (public, secret) = (public.trim(), secret.trim());
        if public.is_empty() || public.contains(':') || secret.is_empty() {
            return None;
        }
        let encoded =
            base64::engine::general_purpose::STANDARD.encode(format!("{public}:{secret}"));
        let mut authorization = HeaderValue::from_str(&format!("Basic {encoded}")).ok()?;
        authorization.set_sensitive(true);
        Some(Self {
            endpoint,
            authorization,
        })
    }

    pub(super) fn build(
        &self,
        timeout: Duration,
        version: &str,
        health: Arc<ExportHealth>,
    ) -> Option<Arc<BatchSpanProcessor>> {
        // Construct the blocking client outside Tokio; only the SDK batch worker does I/O.
        let client = std::thread::Builder::new()
            .name("langfuse-client".into())
            .spawn(move || {
                xai_grok_extra_ca::build_blocking_reqwest_client(|b| {
                    b.timeout(timeout)
                        .connect_timeout(timeout)
                        .redirect(reqwest::redirect::Policy::none())
                })
            })
            .ok()?
            .join()
            .ok()?
            .ok()?;
        let resource = Resource::builder_empty()
            .with_service_name("grok-cli")
            .with_attribute(KeyValue::new("service.version", version.to_owned()))
            .build();
        let exporter = Exporter {
            config: self.clone(),
            client,
            resource: (&resource).into(),
            health,
        };
        Some(Arc::new(BatchSpanProcessor::builder(exporter).build()))
    }
}

// The standard HTTP exporter also reads OTEL_EXPORTER_OTLP_{TRACES_,}HEADERS
// at build time. Use the SDK's protobuf transform with a dedicated client so
// another collector's credentials cannot cross the Langfuse boundary.
#[derive(Debug)]
struct Exporter {
    config: Config,
    client: reqwest::blocking::Client,
    resource: ResourceAttributesWithSchema,
    health: Arc<ExportHealth>,
}

impl SpanExporter for Exporter {
    async fn export(&self, batch: Vec<SpanData>) -> OTelSdkResult {
        let body = ExportTraceServiceRequest {
            resource_spans: group_spans_by_resource_and_scope(batch, &self.resource),
        };
        let response = self
            .client
            .post(self.config.endpoint.clone())
            .header(AUTHORIZATION, self.config.authorization.clone())
            .header(CONTENT_TYPE, "application/x-protobuf")
            .body(body.encode_to_vec())
            .send();
        match response {
            Ok(r) if r.status().is_success() => {
                self.health.export_successes.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            result => {
                self.health.export_failures.fetch_add(1, Ordering::Relaxed);
                let message = match result {
                    Ok(r) => format!("Langfuse export failed: HTTP {}", r.status()),
                    Err(_) => "Langfuse export failed: transport error".into(),
                };
                tracing::warn!("{message}");
                Err(OTelSdkError::InternalFailure(message))
            }
        }
    }
}

/// Completion events already carry elapsed time. Derive the turn trace and
/// root span IDs from the per-prompt UUID so children can finish before their
/// parent without holding an unbounded registry of in-flight turns.
pub(super) fn span(record: &ExternalRecord, ctx: Option<&ExternalCtxSnapshot>) -> Option<SpanData> {
    let event = record.event?;
    let (name, kind) = match event {
        Event::TurnCompleted => ("grok.turn", "agent"),
        Event::ApiRequest | Event::ApiError => ("grok.model", "generation"),
        Event::ToolResult => ("grok.tool", "tool"),
        _ => return None,
    };
    let attr = |key| record.attrs.iter().find(|(k, _)| *k == key).map(|(_, v)| v);
    let text = |key| match attr(key) {
        Some(AttrValue::Str(s)) => Some(s.as_str()),
        _ => None,
    };
    let number = |key| match attr(key) {
        Some(AttrValue::I64(n)) if *n >= 0 => Some(*n),
        _ => None,
    };
    let session = text(Key::SessionId).or_else(|| ctx.map(|c| c.session_id.as_str()))?;
    let ctx = ctx.filter(|c| c.session_id == session);
    let prompt = ctx
        .and_then(|c| c.prompt_id.as_deref())
        .and_then(|id| Uuid::parse_str(id).ok());
    // A turn aborted before entering the task-local scope can still have a session ID.
    let root = event == Event::TurnCompleted;
    let prompt = prompt.or_else(|| root.then(Uuid::new_v4))?;
    let root_id = SpanId::from(prompt.as_u64_pair().0);
    let (id, parent_span_id) = if root {
        (root_id, SpanId::INVALID)
    } else {
        (SpanId::from(Uuid::new_v4().as_u64_pair().1), root_id)
    };
    let mut attributes = vec![
        KeyValue::new("langfuse.trace.name", "grok.turn"),
        KeyValue::new("langfuse.observation.type", kind),
        KeyValue::new(
            "langfuse.session.id",
            super::emit::scrub_string(Key::SessionId, session.into()),
        ),
    ];
    if let Some(turn) = ctx.and_then(|c| c.turn_number) {
        attributes.push(KeyValue::new("grok.turn.number", i64::from(turn)));
    }
    if let Some(outcome) = text(Key::Outcome) {
        attributes.push(KeyValue::new("grok.outcome", outcome.to_owned()));
    }
    if matches!(event, Event::ApiRequest | Event::ApiError) {
        if let Some(model) = text(Key::Model) {
            attributes.push(KeyValue::new(
                "gen_ai.request.model",
                super::emit::scrub_string(Key::Model, model.into()),
            ));
        }
        for (key, name) in [
            (Key::InputTokens, "gen_ai.usage.input_tokens"),
            (Key::OutputTokens, "gen_ai.usage.output_tokens"),
            (Key::CacheReadTokens, "gen_ai.usage.cache_read.input_tokens"),
            (Key::ReasoningTokens, "gen_ai.usage.reasoning.output_tokens"),
        ] {
            if let Some(value) = number(key) {
                attributes.push(KeyValue::new(name, value));
            }
        }
    } else if event == Event::ToolResult
        && let Some(tool) = text(Key::ToolName)
    {
        // The schema supplies a built-in name or a fixed placeholder before gates are applied.
        attributes.push(KeyValue::new("gen_ai.tool.name", tool.to_owned()));
    }
    let failed = event == Event::ApiError
        || text(Key::Outcome) == Some("error")
        || matches!(attr(Key::Success), Some(AttrValue::Bool(false)));
    let end_time = SystemTime::now();
    let duration = Duration::from_millis(number(Key::DurationMs).unwrap_or_default() as u64);
    Some(SpanData {
        span_context: SpanContext::new(
            TraceId::from(prompt.as_u128()),
            id,
            TraceFlags::SAMPLED,
            false,
            TraceState::default(),
        ),
        parent_span_id,
        parent_span_is_remote: false,
        span_kind: if root {
            SpanKind::Internal
        } else {
            SpanKind::Client
        },
        name: name.into(),
        start_time: end_time.checked_sub(duration).unwrap_or(end_time),
        end_time,
        attributes,
        dropped_attributes_count: 0,
        events: Default::default(),
        links: Default::default(),
        status: if failed {
            Status::error("failed")
        } else {
            Status::Unset
        },
        instrumentation_scope: InstrumentationScope::builder(SCOPE_NAME).build(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, response::Redirect, routing::post};
    use opentelemetry_sdk::trace::SpanProcessor as _;

    #[tokio::test]
    async fn shutdown_drains_pending_spans_without_following_redirects() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let app = Router::new()
            .route(
                "/api/public/otel/v1/traces",
                post(|| async { Redirect::temporary("/other") }),
            )
            .route("/other", post(move || async move { tx.send(()).unwrap() }));
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = Config::resolve(|key| match key {
            "LANGFUSE_BASE_URL" => Some(base.clone()),
            "LANGFUSE_PUBLIC_KEY" | "LANGFUSE_SECRET_KEY" => Some("test".into()),
            _ => None,
        })
        .unwrap();
        let health = Arc::new(ExportHealth::default());
        let processor = config
            .build(Duration::from_secs(2), "test", health.clone())
            .unwrap();
        let record = ExternalRecord {
            event: Some(Event::TurnCompleted),
            attrs: vec![(Key::SessionId, AttrValue::from("session"))],
            ..Default::default()
        };
        processor.on_end(span(&record, None).unwrap());
        let _ = tokio::task::spawn_blocking(move || processor.shutdown())
            .await
            .unwrap();
        assert_eq!(health.export_failures.load(Ordering::Relaxed), 1);
        assert_eq!(health.export_successes.load(Ordering::Relaxed), 0);
        assert!(rx.try_recv().is_err());
        server.abort();
    }
}
