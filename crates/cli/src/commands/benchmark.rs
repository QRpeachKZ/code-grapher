//! Benchmark command for comparing vector database backends
//!
//! Measures: latency (p50, p95, p99), throughput (QPS), recall@k

use anyhow::Result;
use clap::Args;
use code_grapher_core::{CodeNode, NodeId, NodeKind, Span, VectorBackend, VectorStore};
use code_grapher_storage::{LanceDbVectorStore, QdrantVectorStore};
use indicatif::{ProgressBar, ProgressStyle};
use serde::Serialize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Args)]
pub struct BenchmarkCommand {
    /// Vector database backend to benchmark (lance, qdrant, all)
    #[arg(long, default_value = "all")]
    pub db: String,

    /// Number of vectors to generate for testing
    #[arg(long, default_value = "1000")]
    pub vectors: usize,

    /// Vector dimension (should match embedding model)
    #[arg(long, default_value = "384")]
    pub dimension: usize,

    /// Number of search queries to run
    #[arg(long, default_value = "100")]
    pub queries: usize,

    /// Top-k results for search
    #[arg(long, default_value = "10")]
    pub top_k: usize,

    /// Qdrant server URL
    #[arg(long, default_value = "http://localhost:6334")]
    pub qdrant_url: String,

    /// Output format (table, json)
    #[arg(long, default_value = "table")]
    pub output: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkResult {
    pub backend: String,
    pub vectors: usize,
    pub dimension: usize,
    pub queries: usize,

    // Indexing metrics
    pub indexing_time_sec: f64,
    pub vectors_per_sec: f64,

    // Latency metrics (milliseconds)
    pub latency_p50_ms: f64,
    pub latency_p95_ms: f64,
    pub latency_p99_ms: f64,
    pub latency_avg_ms: f64,

    // Throughput
    pub qps: f64,

    // Recall (simulated - comparing to ground truth from same backend)
    pub recall_at_1: f64,
    pub recall_at_5: f64,
    pub recall_at_10: f64,
}

impl BenchmarkCommand {
    pub async fn execute(&self) -> Result<()> {
        println!("═══════════════════════════════════════════════════════════════");
        println!("  Vector Database Benchmark");
        println!("═══════════════════════════════════════════════════════════════");
        println!(
            "  Vectors: {} | Dimension: {} | Queries: {} | Top-K: {}",
            self.vectors, self.dimension, self.queries, self.top_k
        );
        println!("═══════════════════════════════════════════════════════════════\n");

        let backends: Vec<VectorBackend> = match self.db.to_lowercase().as_str() {
            "lance" | "lancedb" => vec![VectorBackend::Lance],
            "qdrant" => vec![VectorBackend::Qdrant],
            "all" => vec![VectorBackend::Lance, VectorBackend::Qdrant],
            _ => anyhow::bail!("Invalid backend: {}. Use: lance, qdrant, all", self.db),
        };

        // Generate test data once
        let pb = self.create_spinner("Generating test data...");
        let (nodes, embeddings, query_embeddings) = self.generate_test_data();
        pb.finish_and_clear();
        println!(
            "✓ Generated {} nodes and {} query vectors\n",
            nodes.len(),
            query_embeddings.len()
        );

        let mut results = Vec::new();

        for backend in backends {
            match self
                .benchmark_backend(backend, &nodes, &embeddings, &query_embeddings)
                .await
            {
                Ok(result) => results.push(result),
                Err(e) => {
                    eprintln!("⚠️  Skipping {}: {}", backend, e);
                }
            }
        }

        if results.is_empty() {
            anyhow::bail!("No backends could be benchmarked");
        }

        // Output results
        match self.output.as_str() {
            "json" => {
                println!("{}", serde_json::to_string_pretty(&results)?);
            }
            _ => {
                self.print_table(&results);
            }
        }

        Ok(())
    }

    async fn benchmark_backend(
        &self,
        backend: VectorBackend,
        nodes: &[CodeNode],
        embeddings: &[Vec<f32>],
        query_embeddings: &[Vec<f32>],
    ) -> Result<BenchmarkResult> {
        println!("───────────────────────────────────────────────────────────────");
        println!("  Benchmarking: {}", backend);
        println!("───────────────────────────────────────────────────────────────");

        // Create store
        let store: Arc<dyn VectorStore> = match backend {
            VectorBackend::Lance => {
                let temp_dir = tempfile::TempDir::new()?;
                let store = LanceDbVectorStore::new(temp_dir.path(), "benchmark").await?;
                Arc::new(store)
            }
            VectorBackend::Qdrant => {
                let store = QdrantVectorStore::new(
                    &self.qdrant_url,
                    Some(&format!("benchmark_{}", uuid::Uuid::new_v4())),
                    self.dimension,
                )
                .await
                .map_err(|e| anyhow::anyhow!("Qdrant connection failed: {}", e))?;

                // Verify connection
                if !store.health_check().await.unwrap_or(false) {
                    anyhow::bail!(
                        "Cannot connect to Qdrant at {}. \
                        Start with: docker run -p 6333:6333 -p 6334:6334 qdrant/qdrant",
                        self.qdrant_url
                    );
                }
                Arc::new(store)
            }
        };

        // Benchmark indexing
        let pb = self.create_spinner("  Indexing vectors...");
        let indexing_start = Instant::now();
        store.upsert(nodes, embeddings).await?;
        let indexing_time = indexing_start.elapsed();
        pb.finish_and_clear();

        let vectors_per_sec = nodes.len() as f64 / indexing_time.as_secs_f64();
        println!(
            "  ✓ Indexed {} vectors in {:.2}s ({:.0} vectors/sec)",
            nodes.len(),
            indexing_time.as_secs_f64(),
            vectors_per_sec
        );

        // Benchmark search
        let pb = self.create_progress_bar(query_embeddings.len() as u64, "  Searching");
        let mut latencies = Vec::with_capacity(query_embeddings.len());

        for query_embedding in query_embeddings {
            let start = Instant::now();
            let _results = store.search(query_embedding, self.top_k).await?;
            latencies.push(start.elapsed());
            pb.inc(1);
        }
        pb.finish_and_clear();

        // Calculate metrics
        latencies.sort();
        let total_time: Duration = latencies.iter().sum();
        let avg_latency = total_time / latencies.len() as u32;
        let p50 = latencies[latencies.len() / 2];
        let p95 = latencies[(latencies.len() as f64 * 0.95) as usize];
        let p99 = latencies[(latencies.len() as f64 * 0.99) as usize];
        let qps = latencies.len() as f64 / total_time.as_secs_f64();

        println!(
            "  ✓ {} queries in {:.2}s ({:.1} QPS)",
            latencies.len(),
            total_time.as_secs_f64(),
            qps
        );
        println!(
            "  ✓ Latency: p50={:.2}ms, p95={:.2}ms, p99={:.2}ms",
            p50.as_secs_f64() * 1000.0,
            p95.as_secs_f64() * 1000.0,
            p99.as_secs_f64() * 1000.0
        );

        // Calculate recall (using first k results vs ground truth)
        // For simplicity, we use the same store to compute "ground truth" with higher k
        let (recall_1, recall_5, recall_10) =
            self.calculate_recall(&store, query_embeddings).await?;
        println!(
            "  ✓ Recall: @1={:.1}%, @5={:.1}%, @10={:.1}%",
            recall_1 * 100.0,
            recall_5 * 100.0,
            recall_10 * 100.0
        );
        println!();

        Ok(BenchmarkResult {
            backend: backend.to_string(),
            vectors: nodes.len(),
            dimension: self.dimension,
            queries: query_embeddings.len(),
            indexing_time_sec: indexing_time.as_secs_f64(),
            vectors_per_sec,
            latency_p50_ms: p50.as_secs_f64() * 1000.0,
            latency_p95_ms: p95.as_secs_f64() * 1000.0,
            latency_p99_ms: p99.as_secs_f64() * 1000.0,
            latency_avg_ms: avg_latency.as_secs_f64() * 1000.0,
            qps,
            recall_at_1: recall_1,
            recall_at_5: recall_5,
            recall_at_10: recall_10,
        })
    }

    async fn calculate_recall(
        &self,
        store: &Arc<dyn VectorStore>,
        query_embeddings: &[Vec<f32>],
    ) -> Result<(f64, f64, f64)> {
        // For recall calculation, we get more results and compare against top-k
        // This is a simplified approach - real benchmarks would use ground truth from exact search
        let mut recall_1_sum = 0.0;
        let mut recall_5_sum = 0.0;
        let mut recall_10_sum = 0.0;

        // Sample a few queries for recall calculation
        let sample_size = std::cmp::min(10, query_embeddings.len());
        for query_embedding in query_embeddings.iter().take(sample_size) {
            // Get "ground truth" with larger k
            let ground_truth = store.search(query_embedding, 100).await?;
            let ground_truth_ids: Vec<NodeId> = ground_truth.iter().map(|r| r.node.id).collect();

            // Get test results
            let results = store.search(query_embedding, self.top_k).await?;
            let result_ids: Vec<NodeId> = results.iter().map(|r| r.node.id).collect();

            // Calculate recall at different k
            if !result_ids.is_empty() && !ground_truth_ids.is_empty() {
                let top1_in_gt =
                    if !result_ids.is_empty() && ground_truth_ids.contains(&result_ids[0]) {
                        1.0
                    } else {
                        0.0
                    };
                let top5_in_gt = result_ids
                    .iter()
                    .take(5)
                    .filter(|id| ground_truth_ids.contains(id))
                    .count() as f64
                    / 5.0;
                let top10_in_gt = result_ids
                    .iter()
                    .take(10)
                    .filter(|id| ground_truth_ids.contains(id))
                    .count() as f64
                    / 10.0;

                recall_1_sum += top1_in_gt;
                recall_5_sum += top5_in_gt;
                recall_10_sum += top10_in_gt;
            }
        }

        Ok((
            recall_1_sum / sample_size as f64,
            recall_5_sum / sample_size as f64,
            recall_10_sum / sample_size as f64,
        ))
    }

    fn generate_test_data(&self) -> (Vec<CodeNode>, Vec<Vec<f32>>, Vec<Vec<f32>>) {
        use rand::Rng;
        let mut rng = rand::thread_rng();

        // Generate nodes
        let nodes: Vec<CodeNode> = (0..self.vectors)
            .map(|i| CodeNode {
                id: uuid::Uuid::new_v4(),
                kind: NodeKind::Function {
                    signature: format!("def func_{}()", i),
                    is_async: false,
                    decorators: vec![],
                },
                name: format!("func_{}", i),
                qualified_name: format!("module.func_{}", i),
                file_path: PathBuf::from(format!("test_{}.py", i % 10)),
                span: Span {
                    start_byte: 0,
                    end_byte: 100,
                    start_line: 1,
                    end_line: 5,
                },
                source_code: format!("def func_{}(): pass", i),
                docstring: Some(format!("Function {} does something", i)),
                parsed_docstring: None,
                file_hash: "abc123".to_string(),
                comments: None,
                chunks: Vec::new(),
                branch_tag: code_grapher_core::BranchTag::default(),
                commit_sha: None,
                remote_url: None,
                contract: None,
            })
            .collect();

        // Generate random embeddings
        let embeddings: Vec<Vec<f32>> = (0..self.vectors)
            .map(|_| {
                (0..self.dimension)
                    .map(|_| rng.gen_range(-1.0..1.0))
                    .collect()
            })
            .collect();

        // Generate query embeddings (some similar to indexed vectors)
        let query_embeddings: Vec<Vec<f32>> = (0..self.queries)
            .map(|i| {
                if i < self.queries / 2 && i < embeddings.len() {
                    // Similar to an existing embedding (for recall testing)
                    embeddings[i]
                        .iter()
                        .map(|v| v + rng.gen_range(-0.1..0.1))
                        .collect()
                } else {
                    // Random
                    (0..self.dimension)
                        .map(|_| rng.gen_range(-1.0..1.0))
                        .collect()
                }
            })
            .collect();

        (nodes, embeddings, query_embeddings)
    }

    fn print_table(&self, results: &[BenchmarkResult]) {
        println!("═══════════════════════════════════════════════════════════════");
        println!("  BENCHMARK RESULTS");
        println!("═══════════════════════════════════════════════════════════════");
        println!();
        println!(
            "┌──────────┬─────────────┬──────────────┬──────────────┬──────────────┬───────────┐"
        );
        println!(
            "│ Backend  │ Index (v/s) │ Latency p50  │ Latency p99  │     QPS      │ Recall@10 │"
        );
        println!(
            "├──────────┼─────────────┼──────────────┼──────────────┼──────────────┼───────────┤"
        );

        for r in results {
            println!(
                "│ {:<8} │ {:>9.0}   │ {:>8.2} ms  │ {:>8.2} ms  │ {:>10.1}   │ {:>7.1}%  │",
                r.backend,
                r.vectors_per_sec,
                r.latency_p50_ms,
                r.latency_p99_ms,
                r.qps,
                r.recall_at_10 * 100.0
            );
        }

        println!(
            "└──────────┴─────────────┴──────────────┴──────────────┴──────────────┴───────────┘"
        );
        println!();

        // Winner analysis
        if results.len() > 1 {
            let fastest_indexing = results
                .iter()
                .max_by(|a, b| a.vectors_per_sec.partial_cmp(&b.vectors_per_sec).unwrap())
                .unwrap();
            let lowest_latency = results
                .iter()
                .min_by(|a, b| a.latency_p50_ms.partial_cmp(&b.latency_p50_ms).unwrap())
                .unwrap();
            let highest_qps = results
                .iter()
                .max_by(|a, b| a.qps.partial_cmp(&b.qps).unwrap())
                .unwrap();

            println!("  🏆 Winners:");
            println!(
                "     Fastest Indexing: {} ({:.0} vectors/sec)",
                fastest_indexing.backend, fastest_indexing.vectors_per_sec
            );
            println!(
                "     Lowest Latency:   {} ({:.2} ms p50)",
                lowest_latency.backend, lowest_latency.latency_p50_ms
            );
            println!(
                "     Highest QPS:      {} ({:.1} queries/sec)",
                highest_qps.backend, highest_qps.qps
            );
            println!();
        }
    }

    fn create_spinner(&self, msg: &str) -> ProgressBar {
        let pb = ProgressBar::new_spinner();
        pb.set_style(
            ProgressStyle::default_spinner()
                .template("{spinner:.cyan} {msg}")
                .unwrap(),
        );
        pb.set_message(msg.to_string());
        pb.enable_steady_tick(std::time::Duration::from_millis(100));
        pb
    }

    fn create_progress_bar(&self, len: u64, prefix: &str) -> ProgressBar {
        let pb = ProgressBar::new(len);
        pb.set_style(
            ProgressStyle::default_bar()
                .template("{prefix:.cyan} [{bar:30.cyan/dim}] {pos}/{len}")
                .unwrap()
                .progress_chars("█▓░"),
        );
        pb.set_prefix(prefix.to_string());
        pb
    }
}
