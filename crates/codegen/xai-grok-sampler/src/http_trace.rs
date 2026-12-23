//! Opt-in observation of model HTTP attempts. Callbacks run inline and must
//! not block. Both request and response bodies may contain sensitive data.

use std::future::Future;
use std::sync::{Arc, Mutex};
use std::task::Poll;

use futures_util::stream::{self, BoxStream, Stream, StreamExt, TryStreamExt};
use tokio_util::bytes::{Bytes, BytesMut};
use xai_grok_sampling_types::Result;

use crate::span_timing::ItemClass;

/// Starts one observation per sampler HTTP attempt, including retries.
pub trait Observer: Send + Sync {
    /// Only the URL path (no query or authority) and uncompressed JSON are supplied.
    fn start(&self, method: &str, path: &str, body: Option<&[u8]>) -> Box<dyn Request>;
}

/// An in-flight attempt. Dropping it without `finish` indicates cancellation
/// or a consumer abandoning the body before completion.
pub trait Request: Send + Sync {
    fn headers(&mut self, status: u16);
    /// Bytes as read by reqwest, before SSE framing or decoding.
    fn chunk(&mut self, bytes: &[u8]);
    /// `None` on success, otherwise a static error category, never error text.
    fn finish(&mut self, error: Option<&'static str>);
}

tokio::task_local! {
    static OBSERVER: Option<Arc<dyn Observer>>;
}

/// Observe requests submitted while polling `fut`. `None` masks an outer scope.
/// The sampler propagates this through its actor, not arbitrary spawned tasks.
pub async fn scope<F: Future>(observer: Option<Arc<dyn Observer>>, fut: F) -> F::Output {
    OBSERVER.scope(observer, fut).await
}

pub(crate) fn current() -> Option<Arc<dyn Observer>> {
    OBSERVER.try_with(Clone::clone).ok().flatten()
}

pub(crate) struct Attempt {
    pub(crate) request: reqwest::Request,
    trace: Option<Box<dyn Request>>,
}

impl Attempt {
    pub(crate) fn start(request: reqwest::Request, json: &[u8]) -> Self {
        let trace = current().map(|observer| {
            observer.start(request.method().as_str(), request.url().path(), Some(json))
        });
        Self { request, trace }
    }

    pub(crate) async fn execute(mut self, client: &reqwest::Client) -> reqwest::Result<Response> {
        let inner = client.execute(self.request).await.inspect_err(|_| {
            if let Some(trace) = &mut self.trace {
                trace.finish(Some("transport"));
            }
        })?;
        if let Some(trace) = &mut self.trace {
            trace.headers(inner.status().as_u16());
        }
        Ok(Response {
            inner,
            trace: self.trace,
        })
    }
}

pub(crate) struct Response {
    inner: reqwest::Response,
    trace: Option<Box<dyn Request>>,
}

impl Response {
    pub(crate) fn status(&self) -> reqwest::StatusCode {
        self.inner.status()
    }

    pub(crate) fn headers(&self) -> &reqwest::header::HeaderMap {
        self.inner.headers()
    }

    /// Non-streaming JSON and HTTP error bodies already require a complete
    /// buffer for parsing. Tee each read into the observer, keeping just that
    /// one buffer and retaining partial observations on read failure.
    pub(crate) async fn bytes(self) -> reqwest::Result<Bytes> {
        let Some(mut trace) = self.trace else {
            return self.inner.bytes().await;
        };
        let success = self.inner.status().is_success();
        let body = self
            .inner
            .bytes_stream()
            .inspect_ok(|bytes| trace.chunk(bytes))
            .try_collect::<BytesMut>()
            .await;
        trace.finish(match &body {
            Err(_) => Some("body"),
            Ok(_) if !success => Some("http_status"),
            Ok(_) => None,
        });
        body.map(BytesMut::freeze)
    }

    pub(crate) fn into_stream(self) -> (impl Stream<Item = reqwest::Result<Bytes>>, StreamTrace) {
        // Both taps are polled by the same stream, never concurrently. The
        // byte tap can't see [DONE], which can end parsing before HTTP EOF.
        let trace = self
            .trace
            .map(|request| Arc::new(Mutex::new(Some(request))));
        let tap = trace.clone();
        let bytes = self.inner.bytes_stream().inspect(move |result| {
            if let (Some(tap), Ok(bytes)) = (&tap, result)
                && let Ok(mut slot) = tap.try_lock()
                && let Some(request) = slot.as_mut()
            {
                request.chunk(bytes);
            }
        });
        (
            bytes,
            StreamTrace {
                trace,
                saw_end: false,
            },
        )
    }
}

type SharedRequest = Arc<Mutex<Option<Box<dyn Request>>>>;
pub(crate) struct StreamTrace {
    trace: Option<SharedRequest>,
    saw_end: bool,
}

impl StreamTrace {
    fn finish(&mut self, error: Option<&'static str>) {
        if let Some(trace) = self.trace.take()
            && let Ok(mut slot) = trace.try_lock()
            && let Some(mut request) = slot.take()
        {
            request.finish(error);
        }
    }

    pub(crate) fn watch<T: Send + 'static>(
        mut self,
        mut stream: BoxStream<'static, Result<T>>,
        classify: fn(&T) -> ItemClass,
    ) -> BoxStream<'static, Result<T>> {
        if self.trace.is_none() {
            return stream;
        }
        stream::poll_fn(move |cx| {
            let next = stream.as_mut().poll_next(cx);
            match &next {
                Poll::Ready(None) => self.finish(None),
                Poll::Ready(Some(Err(_))) => self.finish(Some("stream")),
                Poll::Ready(Some(Ok(item))) => match classify(item) {
                    ItemClass::Error => self.finish(Some("stream")),
                    ItemClass::End => self.saw_end = true,
                    _ => {}
                },
                Poll::Pending => {}
            }
            next
        })
        .boxed()
    }
}

impl Drop for StreamTrace {
    fn drop(&mut self) {
        // Some consumers stop on a terminal event (e.g. response.incomplete);
        // others read trailing SSE bytes. Don't drain or truncate either one.
        if self.saw_end {
            self.finish(None);
        }
    }
}
