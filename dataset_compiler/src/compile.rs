//! One-file compilation: schema pre-scan, then conversion and writing.
//!
//! The schema is derived from a full sequential scan by default.  A parquet
//! file has exactly one schema, so a key discovered late must be modelled
//! before the first record batch is written, and only a full scan can promise
//! that.  ``--pre-scan off`` trades that guarantee for one less read on
//! corpora whose rows are known to be uniform.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use crossbeam_channel::bounded;
use rayon::prelude::*;
use rayon::ThreadPool;
use serde_json::Value;

use crate::build::{build_batch, convert_row, Cell};
use crate::reader::{spawn_reader, ChunkStream, LineChunk, ReaderStats};
use crate::report::{
    iso8601_now, normalize, ColumnSummary, InputSummary, OutputSummary, Report,
};
use crate::schema::{detect_preset, Preset, SchemaBuilder, SchemaPlan};
use crate::write::{EncodedRowGroup, ParquetSink, RowGroupEncoder, SinkStats, WriterOptions};

/// Rows per record batch unless overridden.  Small enough that a correction
/// stays cheap, large enough that per-batch Arrow allocation disappears.
pub const DEFAULT_BATCH_ROWS: usize = 2048;
/// Rows sampled when ``--pre-scan off``.
pub const DEFAULT_SCHEMA_ROWS: usize = 8192;
/// Raw source bytes buffered per chunk.  Bounds memory for corpora whose rows
/// are megabytes long, where a row count alone would not.
const CHUNK_BYTES: usize = 32 * 1024 * 1024;
const PROGRESS_INTERVAL: Duration = Duration::from_secs(5);

/// Footer keys the streaming planner reads back.  Kept here as the single
/// definition of the contract between the compiler and
/// ``dataset/streaming_chunks.py``.
pub const ALIGNED_CHUNK_BYTES_KEY: &str = "instinct.aligned_chunk_bytes";
pub const ALIGNED_CHUNK_ROWS_KEY: &str = "instinct.aligned_chunk_rows";

/// Reproduces the JSONL streaming planner's byte-driven chunk boundaries, so a
/// compiled file can be cut into one row group per chunk and a training cursor
/// keeps its meaning across containers.
///
/// The rule is the one in ``build_jsonl_chunk_plan``: a chunk closes *before*
/// the first line that starts at or past ``chunk_start + chunk_bytes``, and the
/// next boundary is measured from that line.
#[derive(Debug, Clone)]
struct Alignment {
    chunk_bytes: u64,
    boundaries: Vec<u64>,
    rows: u64,
    next_boundary: u64,
}

impl Alignment {
    fn new(chunk_bytes: u64) -> Alignment {
        Alignment {
            chunk_bytes,
            boundaries: Vec::new(),
            rows: 0,
            next_boundary: chunk_bytes,
        }
    }

    /// Whether the row starting at `line_start` closes the current chunk before it.
    fn would_close(&self, line_start: u64) -> bool {
        self.rows > 0 && line_start >= self.next_boundary
    }

    /// One data row, in file order, with the byte offset where it starts.
    fn observe(&mut self, line_start: u64) {
        if self.would_close(line_start) {
            self.boundaries.push(self.rows);
            self.next_boundary = line_start + self.chunk_bytes;
        }
        self.rows += 1;
    }

    /// Cumulative row count at the end of every chunk; the last entry is the
    /// total, matching the planner's chunk list.
    fn finish(mut self) -> Vec<u64> {
        if self.rows > 0 {
            self.boundaries.push(self.rows);
        }
        debug_assert!(
            self.boundaries.windows(2).all(|pair| pair[0] < pair[1]),
            "chunk boundaries must strictly increase"
        );
        self.boundaries
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnError {
    Fail,
    Skip,
}

impl OnError {
    pub fn parse(value: &str) -> Result<OnError> {
        match value.to_ascii_lowercase().as_str() {
            "fail" | "error" => Ok(OnError::Fail),
            "skip" | "ignore" => Ok(OnError::Skip),
            other => bail!("unknown on-error policy {other:?}; expected fail or skip"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct CompileOptions {
    /// Explicit preset; only consulted when ``auto_detect`` is off.
    pub format: Preset,
    pub auto_detect: bool,
    pub text_key: String,
    pub writer: WriterOptions,
    pub batch_rows: usize,
    pub threads: usize,
    pub pre_scan: bool,
    pub schema_rows: usize,
    pub limit: Option<u64>,
    pub overwrite: bool,
    pub on_error: OnError,
    pub quiet: bool,
    pub progress: bool,
    /// ``--align-chunk-bytes``: cut row groups at the same rows the JSONL
    /// streaming planner cuts chunks of this many bytes.
    pub align_chunk_bytes: Option<u64>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        CompileOptions {
            format: Preset::Generic,
            auto_detect: true,
            text_key: "text".to_string(),
            writer: WriterOptions::default(),
            batch_rows: DEFAULT_BATCH_ROWS,
            threads: 0,
            pre_scan: true,
            schema_rows: DEFAULT_SCHEMA_ROWS,
            limit: None,
            overwrite: false,
            on_error: OnError::Fail,
            quiet: false,
            progress: true,
            align_chunk_bytes: None,
        }
    }
}

/// Rows that could not be parsed, with a bounded sample of the reasons.
#[derive(Default)]
struct ErrorTally {
    count: AtomicU64,
    samples: Mutex<Vec<String>>,
}

impl ErrorTally {
    fn record(&self, message: String) {
        self.count.fetch_add(1, Ordering::Relaxed);
        let mut samples = self
            .samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if samples.len() < 5 {
            samples.push(message);
        }
    }

    fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    fn samples(&self) -> Vec<String> {
        self.samples
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

/// One slice of rows `[start..end)` inside an immutable `LineChunk`.
struct LineSlice {
    chunk: Arc<LineChunk>,
    start: usize,
    end: usize,
}

/// One complete Parquet row group waiting to be parsed, Arrow-encoded, and compressed.
struct RawRowGroup {
    index: usize,
    slices: Vec<LineSlice>,
}

/// Choose how many row groups to encode concurrently based on `--threads` and
/// target row-group size so RAM stays bounded while keeping ZSTD saturated.
fn resolve_rg_workers(threads: usize, options: &CompileOptions) -> usize {
    let target_rg_bytes = options
        .align_chunk_bytes
        .unwrap_or(options.writer.row_group_bytes.max(1) as u64)
        .max(1);
    // Budget ~8 GiB of in-flight raw row groups (average live memory is ~half
    // because chunks drop as each worker streams through them).
    let mem_cap = ((8u64 * 1024 * 1024 * 1024) / target_rg_bytes).clamp(2, 16) as usize;
    threads.min(mem_cap).max(1)
}

fn encode_raw_row_group(
    rg: RawRowGroup,
    plan: &SchemaPlan,
    factory: &parquet::arrow::arrow_writer::ArrowRowGroupWriterFactory,
    schema: arrow_schema::SchemaRef,
    options: &CompileOptions,
    errors: &ErrorTally,
    batch_rows: usize,
) -> Result<EncodedRowGroup> {
    let mut encoder = RowGroupEncoder::new(factory, schema, rg.index)?;
    let mut pending_cells: Vec<Vec<Cell>> = Vec::with_capacity(batch_rows);

    for slice in rg.slices {
        for index in slice.start..slice.end {
            let cells = match parse_line(&slice.chunk, index).and_then(|value| convert_row(&value, plan)) {
                Ok(cells) => cells,
                Err(error) => {
                    report_row_error(error, options, errors)?;
                    vec![Cell::Null; plan.columns.len()]
                }
            };
            pending_cells.push(cells);
            if pending_cells.len() >= batch_rows {
                let batch = build_batch(plan, &pending_cells)?;
                encoder.write_batch(&batch)?;
                pending_cells.clear();
            }
        }
        // `slice` (and its Arc<LineChunk>) drops immediately once encoded.
    }
    if !pending_cells.is_empty() {
        let batch = build_batch(plan, &pending_cells)?;
        encoder.write_batch(&batch)?;
        pending_cells.clear();
    }
    encoder.finish()
}

pub fn compile_file(input: &Path, output: &Path, options: &CompileOptions) -> Result<Report> {
    if !input.is_file() {
        bail!("input is not a file: {}", input.display());
    }
    if output.exists() && !options.overwrite {
        bail!(
            "{} already exists; pass --overwrite to replace it",
            output.display()
        );
    }
    let started = Instant::now();
    let threads = resolve_threads(options.threads);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|index| format!("dataset-compiler-{index}"))
        .build()
        .context("cannot start the parse pool")?;
    let input_summary = InputSummary::read(input)?;
    let batch_rows = options.batch_rows.max(1);
    let errors = ErrorTally::default();

    let preset = if options.auto_detect {
        detect_preset(&first_row(input)?, &options.text_key)
    } else {
        options.format
    };

    // The pre-scan reads the file once and the write pass reads it again, so
    // each pass gets its own reader.  Sampling shares one reader with the write
    // pass, because it stops inside the first window it will write.
    let (plan, buffered_chunks, mut stream) = if options.pre_scan {
        // The scan sees every row the write pass will see, so its tally would
        // double count.  It exists only to make `--on-error fail` fatal early.
        let scan_errors = ErrorTally::default();
        let (plan, scan_boundaries, scan_stats) = scan_schema(
            &pool,
            input,
            preset,
            options,
            &scan_errors,
            threads,
            batch_rows,
        )?;
        if options.align_chunk_bytes.is_some() && scan_stats.blank_rows > 0 {
            // The JSONL planner counts a blank line as a row while the compiler
            // does not, so byte-driven boundaries could not be reproduced.
            bail!(
                "--align-chunk-bytes needs a corpus without blank lines; {} has {}",
                input.display(),
                scan_stats.blank_rows
            );
        }
        if let Some(chunk_bytes) = options.align_chunk_bytes {
            let total = *scan_boundaries.last().unwrap_or(&0);
            if total != plan.rows {
                bail!(
                    "aligned boundaries cover {total} rows but the scan saw {}",
                    plan.rows
                );
            }
            if !options.quiet {
                eprintln!(
                    "[dataset_compiler] aligned to {} chunks of <= {} MiB of source bytes",
                    scan_boundaries.len(),
                    chunk_bytes / (1024 * 1024)
                );
            }
        }
        let stream = spawn_reader(input, batch_rows, CHUNK_BYTES, threads.max(1), options.limit)?;
        (plan, Vec::new(), stream)
    } else {
        let scan_errors = ErrorTally::default();
        let mut stream =
            spawn_reader(input, batch_rows, CHUNK_BYTES, threads.max(1), options.limit)?;
        let (plan, buffered_chunks) =
            sample_schema(&pool, &mut stream, preset, options, &scan_errors)?;
        (plan, buffered_chunks, stream)
    };
    if plan.columns.is_empty() {
        bail!("{} has no usable rows", input.display());
    }
    let rg_workers = resolve_rg_workers(threads, options);
    if !options.quiet {
        eprintln!(
            "[dataset_compiler] format={} columns={} schema_rows={} rg_workers={} elapsed={:.1}s",
            plan.preset.name(),
            plan.columns.len(),
            plan.rows,
            rg_workers,
            started.elapsed().as_secs_f64()
        );
    }

    let mut sink = ParquetSink::create(output, plan.arrow_schema(), &options.writer, &[])?;
    let factory = sink.row_group_factory();
    let schema = sink.schema();

    let (job_tx, job_rx) = bounded::<RawRowGroup>(rg_workers);
    let (done_tx, done_rx) = bounded::<EncodedRowGroup>(rg_workers);
    let cancelled = AtomicBool::new(false);
    let first_error: Mutex<Option<anyhow::Error>> = Mutex::new(None);
    let record_err = |err: anyhow::Error| {
        cancelled.store(true, Ordering::Release);
        let mut guard = first_error
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.is_none() {
            *guard = Some(err);
        }
    };

    let mut boundaries: Vec<u64> = Vec::new();
    let mut reader_stats_opt: Option<ReaderStats> = None;

    std::thread::scope(|scope| {
        // Spawn parallel row-group encoder workers (each parses, converts, and
        // ZSTD-compresses its own row group concurrently).
        for _ in 0..rg_workers {
            let job_rx = job_rx.clone();
            let done_tx = done_tx.clone();
            let factory = Arc::clone(&factory);
            let schema = Arc::clone(&schema);
            let plan_ref = &plan;
            let errors_ref = &errors;
            let cancelled_ref = &cancelled;
            let record_err_ref = &record_err;
            scope.spawn(move || {
                while let Ok(rg) = job_rx.recv() {
                    if cancelled_ref.load(Ordering::Acquire) {
                        break;
                    }
                    match encode_raw_row_group(
                        rg,
                        plan_ref,
                        &factory,
                        Arc::clone(&schema),
                        options,
                        errors_ref,
                        batch_rows,
                    ) {
                        Ok(encoded) => {
                            if done_tx.send(encoded).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            record_err_ref(err);
                            break;
                        }
                    }
                }
            });
        }
        drop(job_rx);
        drop(done_tx);

        // Spawn dedicated sequential writer thread that reorders completed row
        // groups into exact file order and splices compressed chunks to disk.
        let sink_ref = &mut sink;
        let cancelled_ref = &cancelled;
        let record_err_ref = &record_err;
        let writer_handle = scope.spawn(move || {
            let mut next_index = 0usize;
            let mut pending: BTreeMap<usize, EncodedRowGroup> = BTreeMap::new();
            let mut last_report = Instant::now();
            while let Ok(encoded) = done_rx.recv() {
                if cancelled_ref.load(Ordering::Acquire) {
                    break;
                }
                pending.insert(encoded.index, encoded);
                while let Some(rg) = pending.remove(&next_index) {
                    if let Err(err) = sink_ref.append_encoded_row_group(rg) {
                        record_err_ref(err);
                        return;
                    }
                    next_index += 1;
                    if options.progress && last_report.elapsed() >= PROGRESS_INTERVAL {
                        eprintln!(
                            "[dataset_compiler] rows={} written={:.1} MiB elapsed={:.1}s",
                            sink_ref.rows_written(),
                            sink_ref.bytes_written() as f64 / (1024.0 * 1024.0),
                            started.elapsed().as_secs_f64()
                        );
                        last_report = Instant::now();
                    }
                }
            }
        });

        // Dispatcher on main thread: slice incoming chunks into exact row groups
        // (aligned byte boundaries or row_group_rows/row_group_bytes) and push to workers.
        let mut alignment = options.align_chunk_bytes.map(Alignment::new);
        let max_rg_rows = options.writer.row_group_rows.max(1);
        let max_rg_bytes = options.writer.row_group_bytes.max(1);
        let mut rg_index = 0usize;
        let mut cur_slices: Vec<LineSlice> = Vec::new();
        let mut cur_rows = 0usize;
        let mut cur_bytes = 0usize;

        let mut dispatch_rg = |slices: &mut Vec<LineSlice>, rows: &mut usize, bytes: &mut usize| -> bool {
            if slices.is_empty() {
                return true;
            }
            let rg = RawRowGroup {
                index: rg_index,
                slices: std::mem::take(slices),
            };
            rg_index += 1;
            *rows = 0;
            *bytes = 0;
            job_tx.send(rg).is_ok()
        };

        let mut process_chunk = |chunk: Arc<LineChunk>| -> bool {
            let n = chunk.len();
            if n == 0 {
                return true;
            }
            let mut slice_start = 0usize;
            if let Some(align) = alignment.as_mut() {
                for i in 0..n {
                    let start_off = chunk.start(i);
                    if align.would_close(start_off) {
                        if i > slice_start {
                            cur_slices.push(LineSlice {
                                chunk: Arc::clone(&chunk),
                                start: slice_start,
                                end: i,
                            });
                        }
                        if !dispatch_rg(&mut cur_slices, &mut cur_rows, &mut cur_bytes) {
                            return false;
                        }
                        slice_start = i;
                    }
                    align.observe(start_off);
                    cur_rows += 1;
                }
            } else {
                for i in 0..n {
                    let line_bytes = chunk.line(i).len();
                    if cur_rows >= max_rg_rows
                        || (cur_rows > 0 && cur_bytes.saturating_add(line_bytes) > max_rg_bytes)
                    {
                        if i > slice_start {
                            cur_slices.push(LineSlice {
                                chunk: Arc::clone(&chunk),
                                start: slice_start,
                                end: i,
                            });
                        }
                        if !dispatch_rg(&mut cur_slices, &mut cur_rows, &mut cur_bytes) {
                            return false;
                        }
                        slice_start = i;
                    }
                    cur_rows += 1;
                    cur_bytes = cur_bytes.saturating_add(line_bytes);
                }
            }
            if slice_start < n {
                cur_slices.push(LineSlice {
                    chunk,
                    start: slice_start,
                    end: n,
                });
            }
            true
        };

        let mut keep_going = true;
        for chunk in buffered_chunks {
            if cancelled.load(Ordering::Acquire) || !process_chunk(chunk) {
                keep_going = false;
                break;
            }
        }
        if keep_going {
            while let Some(chunk) = stream.next_chunk() {
                if cancelled.load(Ordering::Acquire) || !process_chunk(Arc::new(chunk)) {
                    break;
                }
            }
        }
        if !cancelled.load(Ordering::Acquire) {
            let _ = dispatch_rg(&mut cur_slices, &mut cur_rows, &mut cur_bytes);
        }
        drop(job_tx);
        let _ = writer_handle.join();

        if let Some(align) = alignment {
            boundaries = align.finish();
        }
        match stream.finish() {
            Ok(rs) => reader_stats_opt = Some(rs),
            Err(err) => record_err(err),
        }
    });

    if let Some(err) = first_error
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
    {
        drop(sink);
        let _ = std::fs::remove_file(output);
        return Err(err);
    }
    let reader_stats = reader_stats_opt.context("reader did not finish")?;
    if options.align_chunk_bytes.is_some() && reader_stats.blank_rows > 0 {
        drop(sink);
        let _ = std::fs::remove_file(output);
        bail!(
            "--align-chunk-bytes needs a corpus without blank lines; {} has {}",
            input.display(),
            reader_stats.blank_rows
        );
    }
    if let Some(chunk_bytes) = options.align_chunk_bytes {
        if !options.pre_scan && !options.quiet {
            eprintln!(
                "[dataset_compiler] aligned to {} chunks of <= {} MiB of source bytes (single-pass)",
                boundaries.len(),
                chunk_bytes / (1024 * 1024)
            );
        }
        let metadata = alignment_metadata(options, &boundaries);
        sink.append_metadata(&metadata);
    }
    let stats = sink.finish()?;
    if reader_stats.rows != stats.rows {
        bail!(
            "compiled {} rows but read {}; the output is incomplete",
            stats.rows,
            reader_stats.rows
        );
    }
    Ok(build_report(
        output,
        &plan,
        &stats,
        input_summary,
        reader_stats,
        errors,
        options,
        threads,
        started.elapsed(),
        &boundaries,
    ))
}

/// Parse the first non-blank row; ``--format auto`` names the family from it.
fn first_row(input: &Path) -> Result<Value> {
    crate::reader::first_row(input)
}

fn resolve_threads(requested: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(4)
}

/// Full sequential scan: the schema covers every row of the source, and the
/// aligned chunk boundaries are derived from the same pass.
fn scan_schema(
    pool: &ThreadPool,
    input: &Path,
    preset: Preset,
    options: &CompileOptions,
    errors: &ErrorTally,
    threads: usize,
    batch_rows: usize,
) -> Result<(SchemaPlan, Vec<u64>, ReaderStats)> {
    let mut stream = spawn_reader(input, batch_rows, CHUNK_BYTES, threads.max(1), options.limit)?;
    let mut merged = SchemaBuilder::new(preset, &options.text_key);
    let mut alignment = options.align_chunk_bytes.map(Alignment::new);
    let pieces = pool.current_num_threads().max(1);
    while let Some(chunk) = stream.next_chunk() {
        if let Some(alignment) = alignment.as_mut() {
            for index in 0..chunk.len() {
                alignment.observe(chunk.start(index));
            }
        }
        let ranges = split_ranges(chunk.len(), pieces);
        let parts: Vec<Result<SchemaBuilder>> = pool.install(|| {
            ranges
                .par_iter()
                .map(|(start, end)| {
                    let mut builder = SchemaBuilder::new(preset, &options.text_key);
                    for index in *start..*end {
                        match parse_line(&chunk, index) {
                            Ok(value) => builder.observe(&value)?,
                            Err(error) => report_row_error(error, options, errors)?,
                        }
                    }
                    Ok(builder)
                })
                .collect()
        });
        for part in parts {
            merged.merge(&part?);
        }
        stream.recycle(chunk);
    }
    let stats = stream.finish()?;
    let boundaries = alignment.map(Alignment::finish).unwrap_or_default();
    Ok((merged.finish()?, boundaries, stats))
}

/// Sample leading rows instead of scanning the file twice.  Every raw chunk read
/// here is returned intact so no row or byte offset is lost when the schema locks.
fn sample_schema(
    pool: &ThreadPool,
    stream: &mut ChunkStream,
    preset: Preset,
    options: &CompileOptions,
    errors: &ErrorTally,
) -> Result<(SchemaPlan, Vec<Arc<LineChunk>>)> {
    let target = options.schema_rows.max(1);
    let mut builder = SchemaBuilder::new(preset, &options.text_key);
    let mut buffered: Vec<Arc<LineChunk>> = Vec::new();
    let mut seen_rows = 0usize;
    while let Some(chunk) = stream.next_chunk() {
        let chunk = Arc::new(chunk);
        let parsed: Vec<Result<Value>> = pool.install(|| {
            (0..chunk.len())
                .into_par_iter()
                .map(|index| parse_line(&chunk, index))
                .collect()
        });
        for value in parsed {
            match value {
                Ok(value) => builder.observe(&value)?,
                Err(error) => report_row_error(error, options, errors)?,
            }
        }
        seen_rows += chunk.len();
        buffered.push(chunk);
        if seen_rows >= target {
            break;
        }
    }
    Ok((builder.finish()?, buffered))
}

fn parse_line(chunk: &LineChunk, index: usize) -> Result<Value> {
    serde_json::from_slice::<Value>(chunk.line(index))
        .map_err(|error| anyhow!("row {}: invalid JSON: {error}", chunk.row_number(index)))
}

fn report_row_error(
    error: anyhow::Error,
    options: &CompileOptions,
    errors: &ErrorTally,
) -> Result<()> {
    if options.on_error == OnError::Fail {
        return Err(error);
    }
    errors.record(error.to_string());
    Ok(())
}

fn split_ranges(count: usize, pieces: usize) -> Vec<(usize, usize)> {
    if count == 0 {
        return Vec::new();
    }
    let slice = count.div_ceil(pieces.max(1)).max(1);
    (0..count)
        .step_by(slice)
        .map(|start| (start, (start + slice).min(count)))
        .collect()
}

/// Footer metadata that lets the streaming planner reuse these exact chunks.
fn alignment_metadata(options: &CompileOptions, boundaries: &[u64]) -> Vec<(String, String)> {
    match options.align_chunk_bytes {
        Some(chunk_bytes) if !boundaries.is_empty() => vec![
            (ALIGNED_CHUNK_BYTES_KEY.to_string(), chunk_bytes.to_string()),
            (
                ALIGNED_CHUNK_ROWS_KEY.to_string(),
                boundaries
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            ),
        ],
        _ => Vec::new(),
    }
}

#[allow(clippy::too_many_arguments)]
fn build_report(
    output: &Path,
    plan: &SchemaPlan,
    stats: &SinkStats,
    input_summary: InputSummary,
    reader_stats: ReaderStats,
    errors: ErrorTally,
    options: &CompileOptions,
    threads: usize,
    elapsed: Duration,
    boundaries: &[u64],
) -> Report {
    let mut warnings: Vec<String> = plan.notes.clone();
    for sample in errors.samples() {
        warnings.push(format!("skipped {sample}"));
    }
    if errors.count() > 0 {
        warnings.push(format!(
            "{} rows could not be parsed and were written as all-null placeholders",
            errors.count()
        ));
    }
    let seconds = elapsed.as_secs_f64();
    Report {
        name: output
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_default(),
        created_at: iso8601_now(),
        tool: format!("dataset_compiler {}", env!("CARGO_PKG_VERSION")),
        format: plan.preset.name().to_string(),
        input: input_summary,
        output: OutputSummary {
            path: normalize(output),
            bytes: stats.bytes,
            rows: stats.rows,
            row_groups: stats.row_groups,
            sha256: stats.sha256.clone(),
        },
        compression: options.writer.compression_label(),
        row_group_rows: options.writer.row_group_rows,
        batch_rows: options.batch_rows,
        threads,
        schema_scanned_rows: plan.rows,
        aligned_chunk_bytes: options.align_chunk_bytes.filter(|_| !boundaries.is_empty()),
        aligned_chunks: (!boundaries.is_empty()).then_some(boundaries.len()),
        skipped_rows: errors.count(),
        elapsed_seconds: seconds,
        throughput_mb_per_s: if seconds > 0.0 {
            reader_stats.bytes as f64 / (1024.0 * 1024.0) / seconds
        } else {
            0.0
        },
        columns: plan
            .describe()
            .into_iter()
            .map(|(name, data_type, nullable)| ColumnSummary {
                name,
                data_type,
                nullable,
            })
            .collect(),
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::write::CompressionArg;
    use std::io::Write;

    fn write_jsonl(lines: &[&str]) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for line in lines {
            writeln!(file, "{line}").unwrap();
        }
        file.flush().unwrap();
        file
    }

    fn compile(lines: &[&str], options: CompileOptions) -> (tempfile::TempDir, Report) {
        let input = write_jsonl(lines);
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("out.parquet");
        let report = compile_file(input.path(), &output, &options).unwrap();
        (directory, report)
    }

    fn quiet_options() -> CompileOptions {
        CompileOptions {
            quiet: true,
            progress: false,
            threads: 2,
            ..CompileOptions::default()
        }
    }

    #[test]
    fn text_corpus_compiles_with_auto_detection() {
        let (_dir, report) = compile(
            &[
                "{\"text\": \"hello\", \"token_count\": 2}",
                "{\"text\": \"world\"}",
            ],
            quiet_options(),
        );
        assert_eq!(report.format, "pretrain");
        assert_eq!(report.output.rows, 2);
        assert_eq!(report.output.row_groups, 1);
        assert_eq!(report.columns[0].name, "text");
        assert_eq!(report.columns[1].name, "token_count");
        assert_eq!(report.skipped_rows, 0);
        assert_eq!(report.output.sha256.len(), 64);
    }

    #[test]
    fn chat_corpus_compiles_with_chosen_format() {
        let options = CompileOptions {
            format: Preset::Sft,
            auto_detect: false,
            ..quiet_options()
        };
        let (_dir, report) = compile(
            &[
                "{\"conversations\": [{\"role\": \"user\", \"content\": \"hi\"}]}",
                "{\"conversations\": [{\"role\": \"user\", \"content\": \"yo\"}]}",
            ],
            options,
        );
        assert_eq!(report.format, "sft");
        assert_eq!(report.columns[0].data_type, "list<struct<role, content>>");
    }

    #[test]
    fn skip_policy_keeps_row_counts_aligned() {
        let options = CompileOptions {
            on_error: OnError::Skip,
            ..quiet_options()
        };
        let (_dir, report) = compile(
            &["{\"text\": \"ok\"}", "{not json}", "{\"text\": \"ok again\"}"],
            options,
        );
        assert_eq!(report.output.rows, 3);
        assert_eq!(report.skipped_rows, 1);
        assert!(report.warnings.iter().any(|note| note.contains("all-null")));
    }

    #[test]
    fn fail_policy_reports_the_offending_row() {
        let input = write_jsonl(&["{\"text\": \"ok\"}", "{not json}"]);
        let directory = tempfile::tempdir().unwrap();
        let error = compile_file(
            input.path(),
            &directory.path().join("out.parquet"),
            &quiet_options(),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("row 2"), "unexpected error: {error}");
    }

    #[test]
    fn existing_output_requires_overwrite() {
        let input = write_jsonl(&["{\"text\": \"ok\"}"]);
        let directory = tempfile::tempdir().unwrap();
        let output = directory.path().join("out.parquet");
        std::fs::write(&output, b"occupied").unwrap();
        assert!(compile_file(input.path(), &output, &quiet_options()).is_err());
        let options = CompileOptions {
            overwrite: true,
            ..quiet_options()
        };
        assert!(compile_file(input.path(), &output, &options).is_ok());
    }

    #[test]
    fn sampled_schema_keeps_every_row() {
        let lines = [
            "{\"text\": \"one\"}",
            "{\"text\": \"two\", \"token_count\": 1}",
            "{\"text\": \"three\"}",
        ];
        let scanned = CompileOptions {
            pre_scan: true,
            ..quiet_options()
        };
        let sampled = CompileOptions {
            pre_scan: false,
            schema_rows: 2,
            ..quiet_options()
        };
        let (_, first) = compile(&lines, scanned);
        let (_, second) = compile(&lines, sampled);
        assert_eq!(first.output.rows, 3);
        assert_eq!(second.output.rows, 3);
        assert_eq!(
            first
                .columns
                .iter()
                .map(|column| column.name.clone())
                .collect::<Vec<_>>(),
            second
                .columns
                .iter()
                .map(|column| column.name.clone())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn sampled_schema_locks_inside_a_large_first_chunk() {
        // One chunk holds every row here, so the schema must lock without the
        // rows that arrived with it being lost.
        let lines: Vec<String> = (0..200)
            .map(|index| format!("{{\"text\": \"row {index}\"}}"))
            .collect();
        let borrowed: Vec<&str> = lines.iter().map(String::as_str).collect();
        let options = CompileOptions {
            pre_scan: false,
            schema_rows: 4,
            ..quiet_options()
        };
        let (_dir, report) = compile(&borrowed, options);
        assert_eq!(report.output.rows, 200);
    }

    #[test]
    fn limit_stops_at_the_requested_row() {
        let options = CompileOptions {
            limit: Some(2),
            ..quiet_options()
        };
        let (_dir, report) = compile(
            &["{\"text\": \"a\"}", "{\"text\": \"b\"}", "{\"text\": \"c\"}"],
            options,
        );
        assert_eq!(report.output.rows, 2);
    }

    #[test]
    fn compression_choice_is_recorded() {
        let options = CompileOptions {
            writer: WriterOptions {
                compression: CompressionArg::Zstd,
                compression_level: Some(3),
                ..WriterOptions::default()
            },
            ..quiet_options()
        };
        let (_dir, report) = compile(&["{\"text\": \"a\"}"], options);
        assert_eq!(report.compression, "zstd(3)");
    }

    #[test]
    fn empty_input_is_rejected() {
        let input = write_jsonl(&[]);
        let directory = tempfile::tempdir().unwrap();
        assert!(compile_file(
            input.path(),
            &directory.path().join("out.parquet"),
            &quiet_options()
        )
        .is_err());
    }

    #[test]
    fn row_order_survives_parallel_parsing() {
        let lines: Vec<String> = (0..500)
            .map(|index| format!("{{\"text\": \"row {index}\"}}"))
            .collect();
        let borrowed: Vec<&str> = lines.iter().map(String::as_str).collect();
        let options = CompileOptions { threads: 4, ..quiet_options() };
        let (_dir, report) = compile(&borrowed, options);
        assert_eq!(report.output.rows, 500);
    }

    #[test]
    fn alignment_closes_a_chunk_before_the_crossing_row() {
        // Mirrors ``build_jsonl_chunk_plan``: a chunk closes before the first
        // line that starts at or past ``chunk_start + chunk_bytes``.
        let mut alignment = Alignment::new(10);
        // Byte offsets:   0   6    12   18   24
        for start in [0u64, 6, 12, 18, 24] {
            alignment.observe(start);
        }
        // Row 3 starts at 12 >= 10, so the first chunk ends after row 2.
        assert_eq!(alignment.finish(), vec![2, 4, 5]);
    }

    #[test]
    fn alignment_handles_a_leading_oversized_row() {
        let mut alignment = Alignment::new(10);
        for start in [0u64, 500, 505] {
            alignment.observe(start);
        }
        assert_eq!(alignment.finish(), vec![1, 3]);
    }

    #[test]
    fn aligned_compile_emits_one_row_group_per_chunk() {
        let lines: Vec<String> = (0..7)
            .map(|index| format!("{{\"text\": \"row {index:02}\"}}"))
            .collect();
        let borrowed: Vec<&str> = lines.iter().map(String::as_str).collect();
        // Two rows of source bytes per chunk, whatever a row costs.
        let chunk_bytes = (lines[0].len() as u64 + 1) * 2;
        let options = CompileOptions {
            align_chunk_bytes: Some(chunk_bytes),
            ..quiet_options()
        };
        let (directory, report) = compile(&borrowed, options);

        assert_eq!(report.output.rows, 7);
        assert_eq!(report.aligned_chunk_bytes, Some(chunk_bytes));
        assert_eq!(report.aligned_chunks, Some(4));
        assert_eq!(report.output.row_groups, 4);

        let summary = crate::read::summarize(&directory.path().join("out.parquet")).unwrap();
        assert_eq!(summary.row_group_rows, vec![2, 2, 2, 1]);
        let metadata = crate::read::footer_metadata(&directory.path().join("out.parquet")).unwrap();
        assert_eq!(
            metadata.get(ALIGNED_CHUNK_ROWS_KEY).map(String::as_str),
            Some("2,4,6,7")
        );
        assert_eq!(
            metadata.get(ALIGNED_CHUNK_BYTES_KEY).map(String::as_str),
            Some(chunk_bytes.to_string().as_str())
        );
    }

    #[test]
    fn unaligned_compile_writes_no_alignment_metadata() {
        let (_dir, report) = compile(&["{\"text\": \"a\"}"], quiet_options());
        assert!(report.aligned_chunk_bytes.is_none());
        assert!(report.aligned_chunks.is_none());
    }

    #[test]
    fn aligned_compile_works_without_pre_scan() {
        let lines: Vec<String> = (0..7)
            .map(|index| format!("{{\"text\": \"row {index:02}\"}}"))
            .collect();
        let borrowed: Vec<&str> = lines.iter().map(String::as_str).collect();
        let chunk_bytes = (lines[0].len() as u64 + 1) * 2;
        let options = CompileOptions {
            pre_scan: false,
            schema_rows: 3,
            align_chunk_bytes: Some(chunk_bytes),
            threads: 4,
            ..quiet_options()
        };
        let (directory, report) = compile(&borrowed, options);

        assert_eq!(report.output.rows, 7);
        assert_eq!(report.aligned_chunk_bytes, Some(chunk_bytes));
        assert_eq!(report.aligned_chunks, Some(4));
        assert_eq!(report.output.row_groups, 4);

        let summary = crate::read::summarize(&directory.path().join("out.parquet")).unwrap();
        assert_eq!(summary.row_group_rows, vec![2, 2, 2, 1]);
        let metadata = crate::read::footer_metadata(&directory.path().join("out.parquet")).unwrap();
        assert_eq!(
            metadata.get(ALIGNED_CHUNK_ROWS_KEY).map(String::as_str),
            Some("2,4,6,7")
        );
        assert_eq!(
            metadata.get(ALIGNED_CHUNK_BYTES_KEY).map(String::as_str),
            Some(chunk_bytes.to_string().as_str())
        );
    }

    #[test]
    fn aligned_compile_without_pre_scan_still_refuses_blank_lines() {
        let input = write_jsonl(&["{\"text\": \"a\"}", "", "{\"text\": \"b\"}"]);
        let directory = tempfile::tempdir().unwrap();
        let out = directory.path().join("o.parquet");
        let options = CompileOptions {
            pre_scan: false,
            align_chunk_bytes: Some(8),
            ..quiet_options()
        };
        let error = compile_file(input.path(), &out, &options)
            .unwrap_err()
            .to_string();
        assert!(error.contains("blank lines"), "unexpected error: {error}");
        assert!(!out.exists());
    }

    #[test]
    fn alignment_refuses_a_corpus_with_blank_lines() {
        let input = write_jsonl(&["{\"text\": \"a\"}", "", "{\"text\": \"b\"}"]);
        let directory = tempfile::tempdir().unwrap();
        let options = CompileOptions {
            align_chunk_bytes: Some(8),
            ..quiet_options()
        };
        let error = compile_file(input.path(), &directory.path().join("o.parquet"), &options)
            .unwrap_err()
            .to_string();
        assert!(error.contains("blank lines"), "unexpected error: {error}");
    }

    #[test]
    fn size_suffixes_parse() {
        use crate::cli::parse_size;

        assert_eq!(parse_size("1073741824").unwrap(), 1024 * 1024 * 1024);
        assert_eq!(parse_size("1GiB").unwrap(), 1024 * 1024 * 1024);
        assert_eq!(parse_size("1024MiB").unwrap(), 1024 * 1024 * 1024);
        assert_eq!(parse_size("2gib").unwrap(), 2 * 1024 * 1024 * 1024);
        assert_eq!(parse_size("512MB").unwrap(), 512_000_000);
        assert!(parse_size("").is_err());
        assert!(parse_size("0GiB").is_err());
        assert!(parse_size("10TiB").is_err());
    }
}
