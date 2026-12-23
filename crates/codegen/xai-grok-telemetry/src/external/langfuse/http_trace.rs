//! The observer travels with a single sampler submission. Each network attempt
//! gets its own guard, including retries and streams dropped before EOF.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

use opentelemetry::KeyValue;
use xai_grok_sampler::http_trace::{Observer, Request};

use super::{capture, turn};

pub fn observer() -> Option<Arc<dyn Observer>> {
    Some(Arc::new(Submission {
        ctx: turn::current()?,
        attempts: AtomicUsize::new(0),
    }))
}

struct Submission {
    ctx: Arc<turn::Context>,
    attempts: AtomicUsize,
}

impl Observer for Submission {
    fn start(&self, method: &str, path: &str, body: Option<&[u8]>) -> Box<dyn Request> {
        let start = SystemTime::now();
        let policy = self.ctx.sink.capture();
        let limit = if policy.http { policy.http_limit } else { 0 };
        let path = capture::text(path.split(['?', '#']).next().unwrap_or(""), 256);
        let mut attrs = vec![
            KeyValue::new("http.request.method", method.to_string()),
            KeyValue::new("url.path", path.clone()),
            KeyValue::new(
                "grok.http.attempt",
                self.attempts.fetch_add(1, Ordering::Relaxed) as i64 + 1,
            ),
        ];
        if limit > 0
            && let Some(body) = body
        {
            if body.len() > limit {
                attrs.push(KeyValue::new("grok.http.request.truncated", true));
            } else if let Some(input) = capture::body(body, limit) {
                attrs.push(KeyValue::new("langfuse.observation.input", input));
            }
        }
        Box::new(Attempt {
            ctx: self.ctx.clone(),
            start,
            name: format!("http:{method} {path}"),
            attrs,
            status: None,
            response: Vec::new(),
            limit,
            finished: false,
        })
    }
}

struct Attempt {
    ctx: Arc<turn::Context>,
    start: SystemTime,
    name: String,
    attrs: Vec<KeyValue>,
    status: Option<u16>,
    response: Vec<u8>,
    limit: usize,
    finished: bool,
}

impl Request for Attempt {
    fn headers(&mut self, status: u16) {
        self.status = Some(status);
        self.attrs.push(KeyValue::new(
            "http.response.status_code",
            i64::from(status),
        ));
        self.attrs.push(KeyValue::new(
            "grok.http.headers_ms",
            self.start.elapsed().unwrap_or_default().as_millis() as i64,
        ));
    }

    fn chunk(&mut self, bytes: &[u8]) {
        if self.limit == 0 {
            return;
        }
        if bytes.len() > self.limit - self.response.len() {
            // Never report a partial JSON object (its secret fields cannot be masked).
            self.limit = 0;
            self.response = Vec::new();
            self.attrs
                .push(KeyValue::new("grok.http.response.truncated", true));
        } else {
            self.response.extend_from_slice(bytes);
        }
    }

    fn finish(&mut self, error: Option<&'static str>) {
        if std::mem::replace(&mut self.finished, true) || !super::super::is_active() {
            return;
        }
        let end = SystemTime::now();
        if self.ctx.sink.capture().http
            && !self.response.is_empty()
            && let Some(output) = capture::body(&self.response, self.limit)
        {
            self.attrs
                .push(KeyValue::new("langfuse.observation.output", output));
        }
        if let Some(category) = error {
            self.attrs.push(KeyValue::new("error.type", category));
        }
        let failed = error.is_some() || self.status.is_none_or(|s| s >= 400);
        self.ctx.emit(self.ctx.span(
            std::mem::take(&mut self.name),
            "span",
            self.start,
            end,
            std::mem::take(&mut self.attrs),
            failed,
        ));
    }
}

impl Drop for Attempt {
    fn drop(&mut self) {
        self.finish(Some("cancelled"));
    }
}
