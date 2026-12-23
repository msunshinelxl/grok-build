//! One root and one billable generation per agent turn. Only live turns are
//! registered; an HTTP attempt keeps its original context even across retries.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::{Duration, SystemTime};

use opentelemetry::trace::{
    SpanContext, SpanId, SpanKind, Status, TraceFlags, TraceId, TraceState,
};
use opentelemetry::{InstrumentationScope, KeyValue};
use opentelemetry_sdk::trace::{SpanData, SpanProcessor};
use parking_lot::Mutex;
use uuid::Uuid;

use super::super::{
    emit::scrub_string,
    schema::{ExternalKey, SCOPE_NAME, sanitize_tool_name},
};
use super::{Sink, capture, sink};
use crate::events::{ModelResponseReceived, Outcome, ToolCallCompleted};

#[derive(Default)]
pub(super) struct Registry {
    turns: Mutex<HashMap<String, Weak<Context>>>,
    children: Mutex<HashMap<String, Arc<Child>>>,
}

struct Child {
    root_session: String,
    parent_trace: Option<TraceId>,
    name: String,
}

/// Holds the relationship across task boundaries and asynchronous child turns.
#[must_use]
pub struct ChildGuard(Option<(Arc<Sink>, String, Arc<Child>)>);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some((sink, id, child)) = self.0.take() {
            let mut children = sink.registry.children.lock();
            if children
                .get(&id)
                .is_some_and(|entry| Arc::ptr_eq(entry, &child))
            {
                children.remove(&id);
            }
        }
    }
}

pub fn register_child(child_id: &str, parent_id: &str, name: &str) -> ChildGuard {
    let Some(sink) = sink() else {
        return ChildGuard(None);
    };
    let parent = sink
        .registry
        .turns
        .lock()
        .get(parent_id)
        .and_then(Weak::upgrade);
    let mut children = sink.registry.children.lock();
    let root_session = parent
        .as_ref()
        .map(|p| p.root_session.clone())
        .or_else(|| children.get(parent_id).map(|c| c.root_session.clone()))
        .unwrap_or_else(|| scrub_string(ExternalKey::SessionId, parent_id.into()));
    let child = Arc::new(Child {
        root_session,
        parent_trace: parent.map(|p| p.trace_id),
        name: capture::text(name, 128),
    });
    children.insert(child_id.into(), child.clone());
    drop(children);
    ChildGuard(Some((sink, child_id.into(), child)))
}

#[derive(Default)]
struct Usage {
    count: i64,
    model: Option<String>,
    tokens: [Option<i64>; 5],
    ticks: Option<i64>,
}

impl Usage {
    fn add(&mut self, event: &ModelResponseReceived) {
        self.count += 1;
        self.model = Some(scrub_string(ExternalKey::Model, event.model_id.clone()));
        for (total, value) in self.tokens.iter_mut().zip([
            event.prompt_tokens,
            event.completion_tokens,
            event.cached_prompt_tokens,
            event.cache_creation_tokens,
            event.reasoning_tokens,
        ]) {
            if let Some(value) = value {
                *total = Some(total.unwrap_or_default().saturating_add(i64::from(value)));
            }
        }
        if let Some(ticks) = event.cost_usd_ticks.filter(|n| *n >= 0) {
            self.ticks = Some(self.ticks.unwrap_or_default().saturating_add(ticks));
        }
    }

    fn attributes(&self, fallback: &str) -> Vec<KeyValue> {
        let model = self
            .model
            .clone()
            .unwrap_or_else(|| scrub_string(ExternalKey::Model, fallback.into()));
        let mut attrs = vec![
            KeyValue::new("gen_ai.request.model", model.clone()),
            KeyValue::new("langfuse.observation.model.name", model),
            KeyValue::new("grok.model.calls", self.count),
        ];
        for (key, value) in [
            "gen_ai.usage.input_tokens",
            "gen_ai.usage.output_tokens",
            "gen_ai.usage.cache_read.input_tokens",
            "gen_ai.usage.cache_creation.input_tokens",
            "gen_ai.usage.reasoning.output_tokens",
        ]
        .into_iter()
        .zip(self.tokens)
        {
            if let Some(n) = value {
                attrs.push(KeyValue::new(key, n));
            }
        }
        // Cached and reasoning tokens are breakdowns, not additional tokens.
        let [input, output, ..] = self.tokens;
        if input.is_some() || output.is_some() {
            let mut usage = serde_json::Map::new();
            if let Some(n) = input {
                usage.insert("input".into(), n.into());
            }
            if let Some(n) = output {
                usage.insert("output".into(), n.into());
            }
            if let (Some(a), Some(b)) = (input, output) {
                usage.insert("total".into(), a.saturating_add(b).into());
            }
            attrs.push(KeyValue::new(
                "langfuse.observation.usage_details",
                serde_json::Value::Object(usage).to_string(),
            ));
        }
        if let Some(ticks) = self.ticks {
            attrs.push(KeyValue::new(
                "langfuse.observation.cost_details",
                serde_json::json!({"total": ticks as f64 / 1e10}).to_string(),
            ));
        }
        attrs
    }
}

pub(super) struct Context {
    pub sink: Arc<Sink>,
    session: String,
    root_session: String,
    child: Option<Arc<Child>>,
    trace_id: TraceId,
    root: SpanId,
    number: u64,
    input: Option<String>,
    title: String,
    usage: Mutex<Usage>,
}

pub(super) fn current() -> Option<Arc<Context>> {
    let sink = sink()?;
    let ctx = crate::session_ctx::external_ctx_snapshot()?;
    let turn = sink.registry.turns.lock().get(&ctx.session_id)?.upgrade()?;
    let prompt = Uuid::parse_str(ctx.prompt_id.as_deref()?).ok()?;
    (turn.trace_id == TraceId::from(prompt.as_u128())).then_some(turn)
}

impl Context {
    pub fn span(
        &self,
        name: String,
        kind: &'static str,
        start: SystemTime,
        end: SystemTime,
        mut attrs: Vec<KeyValue>,
        failed: bool,
    ) -> SpanData {
        let root = kind == "agent";
        attrs.extend([
            KeyValue::new("langfuse.trace.name", self.title.clone()),
            KeyValue::new("langfuse.observation.type", kind),
            KeyValue::new("langfuse.session.id", self.root_session.clone()),
            KeyValue::new("grok.turn.number", self.number as i64),
        ]);
        if let Some(child) = &self.child {
            attrs.push(KeyValue::new(
                "grok.session.id",
                scrub_string(ExternalKey::SessionId, self.session.clone()),
            ));
            if let Some(parent) = child.parent_trace {
                attrs.push(KeyValue::new(
                    "langfuse.trace.metadata.parent_trace_id",
                    parent.to_string(),
                ));
            }
            if self.sink.capture().tools {
                attrs.push(KeyValue::new("grok.agent.name", child.name.clone()));
            }
        }
        if failed {
            attrs.push(KeyValue::new("langfuse.observation.level", "ERROR"));
        }
        let id = if root {
            self.root
        } else {
            SpanId::from(Uuid::new_v4().as_u64_pair().1)
        };
        SpanData {
            span_context: SpanContext::new(
                self.trace_id,
                id,
                TraceFlags::SAMPLED,
                false,
                TraceState::default(),
            ),
            parent_span_id: if root { SpanId::INVALID } else { self.root },
            parent_span_is_remote: false,
            span_kind: if root {
                SpanKind::Internal
            } else {
                SpanKind::Client
            },
            name: name.into(),
            start_time: start,
            end_time: end.max(start),
            attributes: attrs,
            dropped_attributes_count: 0,
            events: Default::default(),
            links: Default::default(),
            status: if failed {
                Status::error("failed")
            } else {
                Status::Unset
            },
            instrumentation_scope: InstrumentationScope::builder(SCOPE_NAME).build(),
        }
    }

    pub fn emit(&self, span: SpanData) {
        if super::super::is_active() {
            self.sink.processor.on_end(span);
        }
    }
}

/// Owned by the shell's completion emitter, which also finalizes aborted tasks.
pub struct Turn {
    pub(super) ctx: Arc<Context>,
    start: SystemTime,
}

impl Turn {
    pub fn captures_output(&self) -> bool {
        super::super::is_active() && self.ctx.sink.capture().output
    }

    pub fn start(session: &str, number: u64, prompt: &str) -> Option<Self> {
        Some(Self::new(sink()?, session, number, prompt))
    }

    pub(super) fn new(sink: Arc<Sink>, session: &str, number: u64, prompt: &str) -> Self {
        let start = SystemTime::now();
        let uuid = crate::session_ctx::external_ctx_snapshot()
            .filter(|ctx| ctx.session_id == session)
            .and_then(|ctx| Uuid::parse_str(ctx.prompt_id.as_deref()?).ok())
            .unwrap_or_else(Uuid::new_v4);
        let child = sink.registry.children.lock().get(session).cloned();
        let root_session = child
            .as_ref()
            .map(|c| c.root_session.clone())
            .unwrap_or_else(|| scrub_string(ExternalKey::SessionId, session.into()));
        let capture = sink.capture();
        let input = capture
            .input
            .then(|| capture::text(prompt, capture.input_limit));
        let title = input
            .as_deref()
            .and_then(|s| s.lines().map(str::trim).find(|s| !s.is_empty()))
            .map(|line| line.chars().take(80).collect())
            .unwrap_or_else(|| {
                if child.is_some() {
                    "grok.subagent".into()
                } else {
                    "grok.turn".into()
                }
            });
        let ctx = Arc::new(Context {
            sink,
            session: session.into(),
            root_session,
            child,
            trace_id: TraceId::from(uuid.as_u128()),
            root: SpanId::from(uuid.as_u64_pair().0),
            number,
            input,
            title,
            usage: Mutex::default(),
        });
        ctx.sink
            .registry
            .turns
            .lock()
            .insert(session.into(), Arc::downgrade(&ctx));
        Self { ctx, start }
    }

    pub fn finish(self, outcome: Outcome, model: &str, answer: Option<&str>) {
        let ctx = &self.ctx;
        let end = SystemTime::now();
        let capture = ctx.sink.capture();
        let failed = matches!(outcome, Outcome::Error);
        let label: &'static str = outcome.into();
        let mut root = vec![KeyValue::new("grok.outcome", label)];
        let mut generation = ctx.usage.lock().attributes(model);
        generation.push(KeyValue::new("grok.outcome", label));
        if capture.input
            && let Some(input) = &ctx.input
        {
            root.push(KeyValue::new("langfuse.trace.input", input.clone()));
            generation.push(KeyValue::new("langfuse.observation.input", input.clone()));
        }
        if capture.output
            && let Some(answer) = answer
        {
            let output = capture::text(answer, capture.output_limit);
            root.push(KeyValue::new("langfuse.trace.output", output.clone()));
            generation.push(KeyValue::new("langfuse.observation.output", output));
        }
        let agent = if ctx.child.is_some() {
            "subagent"
        } else {
            "agent"
        };
        ctx.emit(ctx.span(
            agent.into(),
            "generation",
            self.start,
            end,
            generation,
            failed,
        ));
        ctx.emit(ctx.span("grok.turn".into(), "agent", self.start, end, root, failed));
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        let mut turns = self.ctx.sink.registry.turns.lock();
        if turns
            .get(&self.ctx.session)
            .is_some_and(|c| c.as_ptr() == Arc::as_ptr(&self.ctx))
        {
            turns.remove(&self.ctx.session);
        }
    }
}

pub fn record_model(event: &ModelResponseReceived) {
    if let Some(ctx) = current() {
        ctx.usage.lock().add(event);
    }
}

pub fn record_tool(event: &ToolCallCompleted) {
    let Some(ctx) = current() else { return };
    let end = SystemTime::now();
    let start = end
        .checked_sub(Duration::from_millis(event.duration_ms))
        .unwrap_or(end);
    let capture = ctx.sink.capture();
    let tool = if capture.tools {
        capture::text(&event.tool_name, 128)
    } else {
        sanitize_tool_name(&event.tool_name).to_string()
    };
    let outcome: &'static str = event.outcome.into();
    let mut attrs = vec![
        KeyValue::new("gen_ai.tool.name", tool.clone()),
        KeyValue::new("grok.outcome", outcome),
    ];
    let failed = !event.outcome.ran_successfully();
    if capture.tools {
        if let Some(params) = &event.parameters {
            attrs.push(KeyValue::new(
                "langfuse.observation.input",
                capture::json(params.clone(), capture.input_limit),
            ));
        }
        if let Some(output) = &event.tool_output {
            attrs.push(KeyValue::new(
                "langfuse.observation.output",
                capture::text(output, capture.output_limit),
            ));
        }
        if failed && let Some(error) = &event.error_message {
            attrs.push(KeyValue::new(
                "langfuse.observation.status_message",
                capture::text(error, 4096),
            ));
        }
    }
    ctx.emit(ctx.span(format!("tool:{tool}"), "tool", start, end, attrs, failed));
}
