//! Per-agent Langfuse traces. The dedicated processor never sees internal spans,
//! the global OTEL context, log content gates, or the application's auth provider.

mod capture;
mod http_trace;
mod ingestion;
mod turn;

pub use http_trace::observer;
pub use turn::{ChildGuard, Turn, record_model, record_tool, register_child};

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use base64::Engine as _;
use http::header::{AUTHORIZATION, CONTENT_TYPE, HeaderValue};
use opentelemetry::KeyValue;
use opentelemetry_proto::tonic::collector::trace::v1::{
    ExportTraceServiceRequest, ExportTraceServiceResponse,
};
use opentelemetry_proto::transform::common::tonic::ResourceAttributesWithSchema;
use opentelemetry_proto::transform::trace::tonic::group_spans_by_resource_and_scope;
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::{OTelSdkError, OTelSdkResult};
use opentelemetry_sdk::trace::{BatchConfigBuilder, BatchSpanProcessor, SpanData, SpanExporter};
use prost::Message as _;
use reqwest::Url;

use super::redact::ExportHealth;
use capture::Capture;

pub(super) struct Sink {
    pub(super) processor: BatchSpanProcessor,
    capture: Capture,
    locked: Arc<AtomicBool>,
    registry: turn::Registry,
}

impl Sink {
    pub(super) fn lock_content(&self) {
        self.locked.store(true, Ordering::Release);
    }

    fn capture(&self) -> Capture {
        if self.locked.load(Ordering::Acquire) {
            Capture::default()
        } else {
            self.capture
        }
    }
}

fn sink() -> Option<Arc<Sink>> {
    if !super::is_settings_gate_open() {
        return None;
    }
    super::active_handle()?.langfuse.clone()
}

pub fn captures_tools() -> bool {
    sink().is_some_and(|s| s.capture().tools)
}

#[derive(Clone, Debug)]
pub(super) struct Config {
    endpoint: Url,
    authorization: HeaderValue,
    protocol: Protocol,
    environment: Option<String>,
    interval: Duration,
    capture: Capture,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Protocol {
    Json,
    Protobuf,
    Ingestion,
}

impl Protocol {
    fn accepted(self, bytes: &[u8]) -> bool {
        if self == Self::Protobuf {
            return ExportTraceServiceResponse::decode(bytes)
                .is_ok_and(|r| r.partial_success.is_none_or(|p| p.rejected_spans == 0));
        }
        if bytes.is_empty() {
            return self == Self::Json;
        }
        let Ok(serde_json::Value::Object(response)) = serde_json::from_slice(bytes) else {
            return false;
        };
        if self == Self::Ingestion {
            return response
                .get("errors")
                .and_then(|v| v.as_array())
                .is_some_and(Vec::is_empty);
        }
        response
            .get("partialSuccess")
            .and_then(|p| p.get("rejectedSpans"))
            .is_none_or(|n| n == 0 || n == "0")
    }
}

// Only an absent setting inherits the default. Blank and malformed overrides
// must not inadvertently turn content capture back on.
pub(super) fn default_on(value: Option<String>) -> bool {
    value.is_none_or(|raw| super::config::env_bool(&raw) == Some(true))
}

impl Config {
    pub(super) fn resolve(getenv: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let mut endpoint = Url::parse(getenv("LANGFUSE_BASE_URL")?.trim()).ok()?;
        let public = getenv("LANGFUSE_PUBLIC_KEY")?;
        let secret = getenv("LANGFUSE_SECRET_KEY")?;
        let (public, secret) = (public.trim(), secret.trim());
        if public.is_empty() || public.contains(':') || secret.is_empty() {
            return None;
        }
        let host = endpoint.host_str()?;
        let local = host == "localhost"
            || host
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback());
        let allow_http = local || default_on(getenv("GROK_LANGFUSE_ALLOW_INSECURE_HTTP"));
        if !(endpoint.scheme() == "https" || (endpoint.scheme() == "http" && allow_http))
            || !endpoint.username().is_empty()
            || endpoint.password().is_some()
            || endpoint.query().is_some()
            || endpoint.fragment().is_some()
        {
            return None;
        }
        if !local && endpoint.scheme() == "http" {
            tracing::warn!(
                "Langfuse URL uses plaintext HTTP: credentials and trace data are not encrypted. Use HTTPS or set GROK_LANGFUSE_ALLOW_INSECURE_HTTP=0"
            );
        }
        let protocol = match getenv("GROK_LANGFUSE_PROTOCOL")
            .as_deref()
            .unwrap_or("otlp")
        {
            "otlp" | "otlp-json" => Protocol::Json,
            "otlp-protobuf" => Protocol::Protobuf,
            "ingestion" => Protocol::Ingestion,
            _ => {
                tracing::warn!("Unsupported Langfuse protocol");
                return None;
            }
        };
        let suffix: &[&str] = if protocol == Protocol::Ingestion {
            &["api", "public", "ingestion"]
        } else {
            &["api", "public", "otel", "v1", "traces"]
        };
        endpoint
            .path_segments_mut()
            .ok()?
            .pop_if_empty()
            .extend(suffix);
        let encoded =
            base64::engine::general_purpose::STANDARD.encode(format!("{public}:{secret}"));
        let mut authorization = HeaderValue::from_str(&format!("Basic {encoded}")).ok()?;
        authorization.set_sensitive(true);
        let environment = getenv("LANGFUSE_ENVIRONMENT").filter(|s| !s.is_empty());
        if environment.as_ref().is_some_and(|s| {
            s.len() > 40
                || s.starts_with("langfuse")
                || !s
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"-_".contains(&b))
        }) {
            tracing::warn!("Invalid Langfuse environment");
            return None;
        }
        let interval = getenv("GROK_LANGFUSE_BATCH_INTERVAL_MS")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(3000)
            .clamp(100, 60000);
        Some(Self {
            endpoint,
            authorization,
            protocol,
            environment,
            interval: Duration::from_millis(interval),
            capture: Capture::resolve(getenv),
        })
    }

    pub(super) fn build(
        &self,
        timeout: Duration,
        version: &str,
        health: Arc<ExportHealth>,
    ) -> Option<Arc<Sink>> {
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
        let mut resource = Resource::builder_empty()
            .with_service_name("grok-cli")
            .with_attribute(KeyValue::new("service.version", version.to_owned()));
        if let Some(env) = &self.environment {
            resource =
                resource.with_attribute(KeyValue::new("deployment.environment.name", env.clone()));
        }
        let locked = Arc::new(AtomicBool::new(false));
        let exporter = Exporter {
            config: self.clone(),
            client,
            resource: (&resource.build()).into(),
            health,
            locked: locked.clone(),
        };
        let batch = BatchConfigBuilder::default()
            .with_scheduled_delay(self.interval)
            .with_max_queue_size(128)
            .with_max_export_batch_size(16)
            .build();
        Some(Arc::new(Sink {
            processor: BatchSpanProcessor::builder(exporter)
                .with_batch_config(batch)
                .build(),
            capture: self.capture,
            locked,
            registry: turn::Registry::default(),
        }))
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
    locked: Arc<AtomicBool>,
}

impl SpanExporter for Exporter {
    async fn export(&self, mut batch: Vec<SpanData>) -> OTelSdkResult {
        // Recheck immediately before encoding: the fleet policy can tighten while queued.
        for span in &mut batch {
            if self.locked.load(Ordering::Acquire) {
                capture::remove_content(span);
            }
            if let Some(env) = &self.config.environment {
                span.attributes
                    .push(KeyValue::new("langfuse.environment", env.clone()));
            }
        }
        let protocol = self.config.protocol;
        let (content_type, payload) = if protocol == Protocol::Ingestion {
            (
                "application/json",
                serde_json::to_vec(&ingestion::batch(&batch)),
            )
        } else {
            let body = ExportTraceServiceRequest {
                resource_spans: group_spans_by_resource_and_scope(batch, &self.resource),
            };
            if protocol == Protocol::Protobuf {
                ("application/x-protobuf", Ok(body.encode_to_vec()))
            } else {
                ("application/json", serde_json::to_vec(&body))
            }
        };
        let payload = payload.map_err(|_| {
            self.health.export_failures.fetch_add(1, Ordering::Relaxed);
            OTelSdkError::InternalFailure("Langfuse encoding failed".into())
        })?;
        let response = self
            .client
            .post(self.config.endpoint.clone())
            .header(AUTHORIZATION, self.config.authorization.clone())
            .header(CONTENT_TYPE, content_type)
            .body(payload)
            .send();
        match response {
            Ok(r) if r.status().is_success() => {
                use std::io::Read;
                let mut response = Vec::new();
                if r.take(65537).read_to_end(&mut response).is_err()
                    || response.len() > 65536
                    || !protocol.accepted(&response)
                {
                    self.health.export_failures.fetch_add(1, Ordering::Relaxed);
                    return Err(OTelSdkError::InternalFailure(
                        "Langfuse invalid response or rejected spans".into(),
                    ));
                }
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

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, response::Redirect, routing::post};
    use opentelemetry_sdk::trace::SpanProcessor as _;

    #[test]
    fn explicit_http_url_respects_transport_denial_and_partial_rejections_are_failures() {
        let resolve = |allow: Option<&str>| {
            Config::resolve(|key| match key {
                "LANGFUSE_BASE_URL" => Some("http://example.org:3000".into()),
                "GROK_LANGFUSE_ALLOW_INSECURE_HTTP" => allow.map(str::to_owned),
                "LANGFUSE_PUBLIC_KEY" | "LANGFUSE_SECRET_KEY" => Some("test".into()),
                _ => None,
            })
        };
        assert!(resolve(Some("false")).is_none());
        assert!(resolve(Some("true")).is_some());
        let cfg = resolve(None).unwrap();
        assert_eq!(cfg.endpoint.scheme(), "http");
        assert_eq!(cfg.endpoint.path(), "/api/public/otel/v1/traces");
        assert_eq!(cfg.interval, Duration::from_secs(3));
        assert_eq!(cfg.protocol, Protocol::Json);
        assert!(
            !cfg.protocol
                .accepted(br#"{"partialSuccess":{"rejectedSpans":"1"}}"#)
        );
        assert!(!Protocol::Ingestion.accepted(br#"{"errors":[{"status":400}]}"#));
        assert!(!Protocol::Protobuf.accepted(b"invalid"));
    }

    #[tokio::test]
    async fn legacy_ingestion_uses_the_same_trace_and_generation_ids() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let app = Router::new().route(
            "/api/public/ingestion",
            post(move |body: axum::body::Bytes| async move {
                tx.send(body).unwrap();
                (http::StatusCode::MULTI_STATUS, r#"{"errors":[]}"#)
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let config = Config::resolve(|key| match key {
            "LANGFUSE_BASE_URL" => Some(base.clone()),
            "LANGFUSE_PUBLIC_KEY" | "LANGFUSE_SECRET_KEY" => Some("test".into()),
            "GROK_LANGFUSE_PROTOCOL" => Some("ingestion".into()),
            "GROK_LANGFUSE_CAPTURE_INPUT" => Some("0".into()),
            "LANGFUSE_ENVIRONMENT" => Some("dev".into()),
            _ => None,
        })
        .unwrap();
        let health = Arc::new(ExportHealth::default());
        let sink = config
            .build(Duration::from_secs(2), "test", health.clone())
            .unwrap();
        let turn = Turn::new(sink.clone(), "session", 1, "private-prompt");
        let now = std::time::SystemTime::now();
        for kind in ["agent", "generation", "tool"] {
            let attrs = if kind == "generation" {
                vec![
                    KeyValue::new("langfuse.observation.usage_details", r#"{"input":12}"#),
                    KeyValue::new("langfuse.observation.cost_details", r#"{"total":0.1}"#),
                ]
            } else {
                vec![]
            };
            sink.processor
                .on_end(turn.ctx.span(kind.into(), kind, now, now, attrs, false));
        }
        tokio::task::spawn_blocking(move || sink.processor.shutdown())
            .await
            .unwrap()
            .unwrap();
        let body = rx.try_recv().unwrap();
        assert!(!String::from_utf8_lossy(&body).contains("private-prompt"));
        let request: serde_json::Value = serde_json::from_slice(&body).unwrap();
        let batch = &request["batch"];
        assert_eq!(batch[0]["type"], "trace-create");
        assert_eq!(batch[0]["body"]["sessionId"], "session");
        assert_eq!(batch[0]["body"]["environment"], "dev");
        assert_eq!(batch[1]["type"], "generation-create");
        assert_eq!(batch[1]["body"]["usageDetails"]["input"], 12);
        assert_eq!(batch[1]["body"]["costDetails"]["total"], 0.1);
        assert_eq!(batch[2]["type"], "span-create");
        assert_eq!(batch[1]["body"]["traceId"], batch[0]["body"]["id"]);
        assert_eq!(health.export_successes.load(Ordering::Relaxed), 1);
        server.abort();
    }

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
        let turn = Turn::new(processor.clone(), "session", 0, "prompt");
        let now = std::time::SystemTime::now();
        processor.processor.on_end(turn.ctx.span(
            "grok.turn".into(),
            "agent",
            now,
            now,
            vec![],
            false,
        ));
        let _ = tokio::task::spawn_blocking(move || processor.processor.shutdown())
            .await
            .unwrap();
        assert_eq!(health.export_failures.load(Ordering::Relaxed), 1);
        assert_eq!(health.export_successes.load(Ordering::Relaxed), 0);
        assert!(rx.try_recv().is_err());
        server.abort();
    }
}
