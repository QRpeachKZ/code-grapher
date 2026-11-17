//! Semantic Search Benchmark
//!
//! Measures search quality (precision@k, MRR, nDCG) for NL queries against code.
//! Used to compare search quality before/after LLM descriptions feature.

use anyhow::Result;
use clap::Args;
use code_grapher_core::{CodeNode, Embedder, NodeId, NodeKind, Span};
#[cfg(feature = "local")]
use code_grapher_embedder::create_embedder;
use code_grapher_embedder::EmbeddingModel;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

/// Test case: NL query with expected relevant code
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticTestCase {
    /// Natural language query
    pub query: String,
    /// Expected relevant code snippets (ground truth)
    pub relevant_code_ids: Vec<NodeId>,
    /// Category for analysis (e.g., "validation", "error_handling", "caching")
    pub category: String,
}

/// Benchmark results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticBenchmarkResult {
    /// Mean Reciprocal Rank (position of first relevant result)
    pub mrr: f64,
    /// Precision at K=1
    pub precision_at_1: f64,
    /// Precision at K=5
    pub precision_at_5: f64,
    /// Precision at K=10
    pub precision_at_10: f64,
    /// Recall at K=5
    pub recall_at_5: f64,
    /// Recall at K=10
    pub recall_at_10: f64,
    /// nDCG at K=10 (normalized discounted cumulative gain)
    pub ndcg_at_10: f64,
    /// Per-category results
    pub category_results: HashMap<String, CategoryMetrics>,
    /// Total test cases
    pub total_cases: usize,
    /// Model used
    pub model: String,
    /// Whether LLM descriptions were used
    pub with_descriptions: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CategoryMetrics {
    pub mrr: f64,
    pub precision_at_5: f64,
    pub count: usize,
}

#[derive(Args)]
pub struct SemanticBenchmarkCommand {
    /// Embedding model to use
    #[arg(long, default_value = "bge-small")]
    pub model: String,

    /// Run with LLM descriptions enabled (for comparison)
    #[arg(long)]
    pub with_descriptions: bool,

    /// Output format (table, json)
    #[arg(long, default_value = "table")]
    pub output: String,

    /// Save results to file for later comparison
    #[arg(long)]
    pub save: Option<PathBuf>,

    /// Compare with previous results file
    #[arg(long)]
    pub compare: Option<PathBuf>,
}

impl SemanticBenchmarkCommand {
    pub async fn execute(&self) -> Result<()> {
        // Check for local feature at the start
        #[cfg(not(feature = "local"))]
        return Err(anyhow::anyhow!(
            "Semantic benchmark requires local ML features. Build with 'cargo build --features local'."
        ));

        #[cfg(feature = "local")]
        {
            println!("═══════════════════════════════════════════════════════════════");
            println!("  Semantic Search Quality Benchmark");
            println!("═══════════════════════════════════════════════════════════════");
            println!(
                "  Model: {} | With Descriptions: {}",
                self.model, self.with_descriptions
            );
            println!("═══════════════════════════════════════════════════════════════\n");

            // Generate test data
            println!("📊 Generating test data...");
            let (nodes, test_cases) = Self::generate_test_data();
            println!(
                "   {} code nodes, {} test queries\n",
                nodes.len(),
                test_cases.len()
            );

            // Create embedder
            println!("🔧 Loading embedding model: {}...", self.model);
            let model = EmbeddingModel::from_str(&self.model)?;
            let embedder = create_embedder(model).await?;
            println!("   Model loaded (dim: {})\n", embedder.dimension());

            // Embed all code nodes
            println!("🔢 Embedding code nodes...");
            let code_texts: Vec<String> = nodes
                .iter()
                .map(|n| {
                    if self.with_descriptions {
                        // Simulate LLM descriptions by using extended text
                        Self::get_code_with_description(n)
                    } else {
                        n.to_embedding_text()
                    }
                })
                .collect();

            let code_embeddings = embedder.embed_batch(&code_texts).await?;
            println!("   {} embeddings generated\n", code_embeddings.len());

            // Run benchmark
            println!("🔍 Running search benchmark...");
            let result = self
                .run_benchmark(&embedder, &nodes, &code_embeddings, &test_cases)
                .await?;

            // Output results
            match self.output.as_str() {
                "json" => {
                    println!("{}", serde_json::to_string_pretty(&result)?);
                }
                _ => {
                    self.print_results(&result);
                }
            }

            // Save results if requested
            if let Some(ref path) = self.save {
                let json = serde_json::to_string_pretty(&result)?;
                std::fs::write(path, &json)?;
                println!("\n📁 Results saved to: {}", path.display());
            }

            // Compare with previous results
            if let Some(ref path) = self.compare {
                self.compare_results(&result, path)?;
            }

            Ok(())
        } // end #[cfg(feature = "local")]
    }

    async fn run_benchmark(
        &self,
        embedder: &Arc<dyn Embedder>,
        nodes: &[CodeNode],
        code_embeddings: &[Vec<f32>],
        test_cases: &[SemanticTestCase],
    ) -> Result<SemanticBenchmarkResult> {
        let mut mrr_sum = 0.0;
        let mut p_at_1_sum = 0.0;
        let mut p_at_5_sum = 0.0;
        let mut p_at_10_sum = 0.0;
        let mut r_at_5_sum = 0.0;
        let mut r_at_10_sum = 0.0;
        let mut ndcg_sum = 0.0;

        let mut category_metrics: HashMap<String, (f64, f64, usize)> = HashMap::new();

        for test_case in test_cases {
            // Embed query
            let query_embedding = embedder.embed(&test_case.query).await?;

            // Compute similarities
            let mut similarities: Vec<(usize, f32)> = code_embeddings
                .iter()
                .enumerate()
                .map(|(i, emb)| (i, cosine_similarity(&query_embedding, emb)))
                .collect();

            // Sort by similarity (descending)
            similarities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            // Get top-k results
            let top_10: Vec<NodeId> = similarities
                .iter()
                .take(10)
                .map(|(i, _)| nodes[*i].id)
                .collect();

            let relevant_set: HashSet<NodeId> =
                test_case.relevant_code_ids.iter().copied().collect();

            // MRR: position of first relevant result
            let first_relevant_pos = top_10
                .iter()
                .position(|id| relevant_set.contains(id))
                .map(|p| 1.0 / (p as f64 + 1.0))
                .unwrap_or(0.0);
            mrr_sum += first_relevant_pos;

            // Precision@k
            let hits_at_1 = if top_10
                .first()
                .map(|id| relevant_set.contains(id))
                .unwrap_or(false)
            {
                1.0
            } else {
                0.0
            };
            let hits_at_5: usize = top_10
                .iter()
                .take(5)
                .filter(|id| relevant_set.contains(id))
                .count();
            let hits_at_10: usize = top_10
                .iter()
                .take(10)
                .filter(|id| relevant_set.contains(id))
                .count();

            p_at_1_sum += hits_at_1;
            p_at_5_sum += hits_at_5 as f64 / 5.0;
            p_at_10_sum += hits_at_10 as f64 / 10.0;

            // Recall@k
            let total_relevant = relevant_set.len() as f64;
            r_at_5_sum += hits_at_5 as f64 / total_relevant;
            r_at_10_sum += hits_at_10 as f64 / total_relevant;

            // nDCG@10
            let dcg: f64 = top_10
                .iter()
                .enumerate()
                .map(|(i, id)| {
                    if relevant_set.contains(id) {
                        1.0 / (i as f64 + 2.0).log2()
                    } else {
                        0.0
                    }
                })
                .sum();

            let ideal_dcg: f64 = (0..relevant_set.len().min(10))
                .map(|i| 1.0 / (i as f64 + 2.0).log2())
                .sum();

            let ndcg = if ideal_dcg > 0.0 {
                dcg / ideal_dcg
            } else {
                0.0
            };
            ndcg_sum += ndcg;

            // Per-category metrics
            let entry = category_metrics
                .entry(test_case.category.clone())
                .or_insert((0.0, 0.0, 0));
            entry.0 += first_relevant_pos;
            entry.1 += hits_at_5 as f64 / 5.0;
            entry.2 += 1;
        }

        let n = test_cases.len() as f64;

        let category_results: HashMap<String, CategoryMetrics> = category_metrics
            .into_iter()
            .map(|(cat, (mrr, p5, count))| {
                (
                    cat,
                    CategoryMetrics {
                        mrr: mrr / count as f64,
                        precision_at_5: p5 / count as f64,
                        count,
                    },
                )
            })
            .collect();

        Ok(SemanticBenchmarkResult {
            mrr: mrr_sum / n,
            precision_at_1: p_at_1_sum / n,
            precision_at_5: p_at_5_sum / n,
            precision_at_10: p_at_10_sum / n,
            recall_at_5: r_at_5_sum / n,
            recall_at_10: r_at_10_sum / n,
            ndcg_at_10: ndcg_sum / n,
            category_results,
            total_cases: test_cases.len(),
            model: self.model.clone(),
            with_descriptions: self.with_descriptions,
        })
    }

    fn print_results(&self, result: &SemanticBenchmarkResult) {
        println!("\n═══════════════════════════════════════════════════════════════");
        println!("  SEMANTIC SEARCH BENCHMARK RESULTS");
        println!("═══════════════════════════════════════════════════════════════\n");

        println!("  📊 Overall Metrics ({} test cases):", result.total_cases);
        println!("  ┌──────────────────┬──────────┐");
        println!("  │ Metric           │   Value  │");
        println!("  ├──────────────────┼──────────┤");
        println!("  │ MRR              │   {:.3}  │", result.mrr);
        println!("  │ Precision@1      │   {:.3}  │", result.precision_at_1);
        println!("  │ Precision@5      │   {:.3}  │", result.precision_at_5);
        println!("  │ Precision@10     │   {:.3}  │", result.precision_at_10);
        println!("  │ Recall@5         │   {:.3}  │", result.recall_at_5);
        println!("  │ Recall@10        │   {:.3}  │", result.recall_at_10);
        println!("  │ nDCG@10          │   {:.3}  │", result.ndcg_at_10);
        println!("  └──────────────────┴──────────┘\n");

        println!("  📁 Per-Category Results:");
        println!("  ┌─────────────────────┬───────┬───────────┬───────┐");
        println!("  │ Category            │  MRR  │  P@5      │ Count │");
        println!("  ├─────────────────────┼───────┼───────────┼───────┤");

        let mut categories: Vec<_> = result.category_results.iter().collect();
        categories.sort_by_key(|(k, _)| k.as_str());

        for (category, metrics) in categories {
            println!(
                "  │ {:<19} │ {:.3} │   {:.3}   │  {:>3}  │",
                category, metrics.mrr, metrics.precision_at_5, metrics.count
            );
        }
        println!("  └─────────────────────┴───────┴───────────┴───────┘");
    }

    fn compare_results(&self, current: &SemanticBenchmarkResult, path: &PathBuf) -> Result<()> {
        let previous: SemanticBenchmarkResult =
            serde_json::from_str(&std::fs::read_to_string(path)?)?;

        println!("\n═══════════════════════════════════════════════════════════════");
        println!("  COMPARISON: Before vs After");
        println!("═══════════════════════════════════════════════════════════════\n");

        println!(
            "  Before: {} (descriptions: {})",
            previous.model, previous.with_descriptions
        );
        println!(
            "  After:  {} (descriptions: {})\n",
            current.model, current.with_descriptions
        );

        let delta = |before: f64, after: f64| -> String {
            let diff = (after - before) * 100.0;
            if diff > 0.0 {
                format!("+{:.1}%", diff)
            } else {
                format!("{:.1}%", diff)
            }
        };

        println!("  ┌──────────────────┬──────────┬──────────┬───────────┐");
        println!("  │ Metric           │  Before  │  After   │   Delta   │");
        println!("  ├──────────────────┼──────────┼──────────┼───────────┤");
        println!(
            "  │ MRR              │   {:.3}  │   {:.3}  │  {}  │",
            previous.mrr,
            current.mrr,
            delta(previous.mrr, current.mrr)
        );
        println!(
            "  │ Precision@1      │   {:.3}  │   {:.3}  │  {}  │",
            previous.precision_at_1,
            current.precision_at_1,
            delta(previous.precision_at_1, current.precision_at_1)
        );
        println!(
            "  │ Precision@5      │   {:.3}  │   {:.3}  │  {}  │",
            previous.precision_at_5,
            current.precision_at_5,
            delta(previous.precision_at_5, current.precision_at_5)
        );
        println!(
            "  │ Precision@10     │   {:.3}  │   {:.3}  │  {}  │",
            previous.precision_at_10,
            current.precision_at_10,
            delta(previous.precision_at_10, current.precision_at_10)
        );
        println!(
            "  │ nDCG@10          │   {:.3}  │   {:.3}  │  {}  │",
            previous.ndcg_at_10,
            current.ndcg_at_10,
            delta(previous.ndcg_at_10, current.ndcg_at_10)
        );
        println!("  └──────────────────┴──────────┴──────────┴───────────┘");

        // Summary
        let improvement =
            (current.precision_at_5 - previous.precision_at_5) / previous.precision_at_5 * 100.0;
        if improvement > 0.0 {
            println!("\n  🎯 Precision@5 improved by {:.1}%", improvement);
        } else if improvement < 0.0 {
            println!("\n  ⚠️  Precision@5 decreased by {:.1}%", -improvement);
        } else {
            println!("\n  📊 No change in Precision@5");
        }

        Ok(())
    }

    /// Generate test data with known relevant pairs
    /// Includes many distractor nodes to make the benchmark challenging
    fn generate_test_data() -> (Vec<CodeNode>, Vec<SemanticTestCase>) {
        let mut nodes = Vec::new();
        let mut test_cases = Vec::new();

        // ==========================================================
        // Category: Validation - Target and Distractors
        // ==========================================================

        // TARGET: Email validation (what we're looking for)
        let email_validator_id = uuid::Uuid::new_v4();
        nodes.push(CodeNode {
            id: email_validator_id,
            kind: NodeKind::Function {
                signature: "def validate_email_format(s: str) -> bool".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "validate_email_format".to_string(),
            qualified_name: "validators.email.validate_email_format".to_string(),
            file_path: PathBuf::from("validators/email.py"),
            span: Span {
                start_byte: 0,
                end_byte: 200,
                start_line: 1,
                end_line: 10,
            },
            source_code: r#"def validate_email_format(s: str) -> bool:
    import re
    pattern = r'^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$'
    return bool(re.match(pattern, s))"#
                .to_string(),
            docstring: None, // No docstring - relies only on code
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Similar function name, different purpose
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def format_email_address(name: str, domain: str) -> str".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "format_email_address".to_string(),
            qualified_name: "utils.email.format_email_address".to_string(),
            file_path: PathBuf::from("utils/email.py"),
            span: Span {
                start_byte: 0,
                end_byte: 150,
                start_line: 1,
                end_line: 5,
            },
            source_code: r#"def format_email_address(name: str, domain: str) -> str:
    return f"{name}@{domain}""#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Email sending (not validation)
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "async def send_email(to: str, subject: str, body: str)".to_string(),
                is_async: true,
                decorators: vec![],
            },
            name: "send_email".to_string(),
            qualified_name: "services.mail.send_email".to_string(),
            file_path: PathBuf::from("services/mail.py"),
            span: Span {
                start_byte: 0,
                end_byte: 250,
                start_line: 1,
                end_line: 10,
            },
            source_code: r#"async def send_email(to: str, subject: str, body: str):
    smtp = await aiosmtplib.connect()
    await smtp.send_message(msg)"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Email template rendering
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def render_email_template(template_name: str, context: dict) -> str"
                    .to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "render_email_template".to_string(),
            qualified_name: "templates.email.render_email_template".to_string(),
            file_path: PathBuf::from("templates/email.py"),
            span: Span {
                start_byte: 0,
                end_byte: 200,
                start_line: 1,
                end_line: 8,
            },
            source_code: r#"def render_email_template(template_name: str, context: dict) -> str:
    template = jinja_env.get_template(template_name)
    return template.render(**context)"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Email config
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Class {
                bases: vec!["BaseSettings".to_string()],
                decorators: vec![],
            },
            name: "EmailConfig".to_string(),
            qualified_name: "config.email.EmailConfig".to_string(),
            file_path: PathBuf::from("config/email.py"),
            span: Span {
                start_byte: 0,
                end_byte: 300,
                start_line: 1,
                end_line: 12,
            },
            source_code: r#"class EmailConfig(BaseSettings):
    smtp_host: str
    smtp_port: int = 587
    smtp_user: str
    smtp_password: str"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        test_cases.push(SemanticTestCase {
            query: "function to validate email address format".to_string(),
            relevant_code_ids: vec![email_validator_id],
            category: "validation".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "check if string is valid email using regex".to_string(),
            relevant_code_ids: vec![email_validator_id],
            category: "validation".to_string(),
        });

        // ==========================================================
        // Category: Error Handling - Target and Distractors
        // ==========================================================

        // TARGET: Global exception handler
        let error_handler_id = uuid::Uuid::new_v4();
        nodes.push(CodeNode {
            id: error_handler_id,
            kind: NodeKind::Function {
                signature: "async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse".to_string(),
                is_async: true,
                decorators: vec!["app.exception_handler(Exception)".to_string()],
            },
            name: "global_exception_handler".to_string(),
            qualified_name: "api.middleware.global_exception_handler".to_string(),
            file_path: PathBuf::from("api/middleware.py"),
            span: Span { start_byte: 0, end_byte: 400, start_line: 1, end_line: 20 },
            source_code: r#"@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"error": "Internal server error"})"#.to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
                            branch_tag: code_grapher_core::BranchTag::default(),
                            commit_sha: None,
                            remote_url: None,
                            contract: None,
        });

        // DISTRACTOR: Specific exception class
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Class {
                bases: vec!["Exception".to_string()],
                decorators: vec![],
            },
            name: "ValidationError".to_string(),
            qualified_name: "exceptions.ValidationError".to_string(),
            file_path: PathBuf::from("exceptions.py"),
            span: Span {
                start_byte: 0,
                end_byte: 150,
                start_line: 1,
                end_line: 6,
            },
            source_code: r#"class ValidationError(Exception):
    def __init__(self, field: str, message: str):
        self.field = field
        super().__init__(message)"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Error logging utility
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def log_exception(exc: Exception, context: dict)".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "log_exception".to_string(),
            qualified_name: "utils.logging.log_exception".to_string(),
            file_path: PathBuf::from("utils/logging.py"),
            span: Span {
                start_byte: 0,
                end_byte: 200,
                start_line: 1,
                end_line: 8,
            },
            source_code: r#"def log_exception(exc: Exception, context: dict):
    logger.exception(f"Error: {exc}", extra=context)"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Error response formatter
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def format_error_response(status: int, message: str) -> dict"
                    .to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "format_error_response".to_string(),
            qualified_name: "api.responses.format_error_response".to_string(),
            file_path: PathBuf::from("api/responses.py"),
            span: Span {
                start_byte: 0,
                end_byte: 180,
                start_line: 1,
                end_line: 6,
            },
            source_code: r#"def format_error_response(status: int, message: str) -> dict:
    return {"status": status, "error": message}"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        test_cases.push(SemanticTestCase {
            query: "global error handler for API exceptions".to_string(),
            relevant_code_ids: vec![error_handler_id],
            category: "error_handling".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "catch all unhandled exceptions in REST API".to_string(),
            relevant_code_ids: vec![error_handler_id],
            category: "error_handling".to_string(),
        });

        // ==========================================================
        // Category: Caching - Target and Distractors
        // ==========================================================

        // TARGET: In-memory cache with TTL
        let cache_decorator_id = uuid::Uuid::new_v4();
        nodes.push(CodeNode {
            id: cache_decorator_id,
            kind: NodeKind::Function {
                signature: "def ttl_cache(max_age: int = 300)".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "ttl_cache".to_string(),
            qualified_name: "utils.cache.ttl_cache".to_string(),
            file_path: PathBuf::from("utils/cache.py"),
            span: Span {
                start_byte: 0,
                end_byte: 400,
                start_line: 1,
                end_line: 20,
            },
            source_code: r#"def ttl_cache(max_age: int = 300):
    def decorator(func):
        _cache = {}
        def wrapper(*args):
            key = str(args)
            if key in _cache:
                value, timestamp = _cache[key]
                if time.time() - timestamp < max_age:
                    return value
            result = func(*args)
            _cache[key] = (result, time.time())
            return result
        return wrapper
    return decorator"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Cache clearing
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def clear_all_caches()".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "clear_all_caches".to_string(),
            qualified_name: "utils.cache.clear_all_caches".to_string(),
            file_path: PathBuf::from("utils/cache.py"),
            span: Span {
                start_byte: 500,
                end_byte: 600,
                start_line: 25,
                end_line: 30,
            },
            source_code: r#"def clear_all_caches():
    for cache in _registered_caches:
        cache.clear()"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Cache statistics
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def get_cache_stats() -> dict".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "get_cache_stats".to_string(),
            qualified_name: "utils.cache.get_cache_stats".to_string(),
            file_path: PathBuf::from("utils/cache.py"),
            span: Span {
                start_byte: 600,
                end_byte: 750,
                start_line: 32,
                end_line: 40,
            },
            source_code: r#"def get_cache_stats() -> dict:
    return {"hits": _hits, "misses": _misses, "size": len(_cache)}"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Redis connection (not TTL cache)
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "async def get_redis_connection() -> Redis".to_string(),
                is_async: true,
                decorators: vec![],
            },
            name: "get_redis_connection".to_string(),
            qualified_name: "db.redis.get_redis_connection".to_string(),
            file_path: PathBuf::from("db/redis.py"),
            span: Span {
                start_byte: 0,
                end_byte: 200,
                start_line: 1,
                end_line: 8,
            },
            source_code: r#"async def get_redis_connection() -> Redis:
    return await aioredis.from_url(settings.redis_url)"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        test_cases.push(SemanticTestCase {
            query: "caching decorator with TTL expiration".to_string(),
            relevant_code_ids: vec![cache_decorator_id],
            category: "caching".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "memoization with time-based cache invalidation".to_string(),
            relevant_code_ids: vec![cache_decorator_id],
            category: "caching".to_string(),
        });

        // ==========================================================
        // Category: Authentication - Target and Distractors
        // ==========================================================

        // TARGET: JWT verification
        let jwt_verify_id = uuid::Uuid::new_v4();
        nodes.push(CodeNode {
            id: jwt_verify_id,
            kind: NodeKind::Function {
                signature: "def decode_jwt(token: str) -> dict".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "decode_jwt".to_string(),
            qualified_name: "auth.tokens.decode_jwt".to_string(),
            file_path: PathBuf::from("auth/tokens.py"),
            span: Span {
                start_byte: 0,
                end_byte: 350,
                start_line: 1,
                end_line: 15,
            },
            source_code: r#"def decode_jwt(token: str) -> dict:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=["HS256"])
        if payload["exp"] < time.time():
            raise TokenExpiredError()
        return payload
    except jwt.InvalidTokenError:
        raise InvalidTokenError()"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: JWT creation (not verification)
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def create_access_token(user_id: int, expires_in: int = 3600) -> str"
                    .to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "create_access_token".to_string(),
            qualified_name: "auth.tokens.create_access_token".to_string(),
            file_path: PathBuf::from("auth/tokens.py"),
            span: Span {
                start_byte: 400,
                end_byte: 600,
                start_line: 20,
                end_line: 30,
            },
            source_code: r#"def create_access_token(user_id: int, expires_in: int = 3600) -> str:
    payload = {"sub": user_id, "exp": time.time() + expires_in}
    return jwt.encode(payload, SECRET_KEY, algorithm="HS256")"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Password hashing (not JWT)
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def hash_password(password: str) -> str".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "hash_password".to_string(),
            qualified_name: "auth.password.hash_password".to_string(),
            file_path: PathBuf::from("auth/password.py"),
            span: Span {
                start_byte: 0,
                end_byte: 150,
                start_line: 1,
                end_line: 5,
            },
            source_code: r#"def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt())"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: User authentication (uses JWT but not the verifier)
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "async def authenticate_user(username: str, password: str) -> User"
                    .to_string(),
                is_async: true,
                decorators: vec![],
            },
            name: "authenticate_user".to_string(),
            qualified_name: "auth.service.authenticate_user".to_string(),
            file_path: PathBuf::from("auth/service.py"),
            span: Span {
                start_byte: 0,
                end_byte: 300,
                start_line: 1,
                end_line: 12,
            },
            source_code: r#"async def authenticate_user(username: str, password: str) -> User:
    user = await db.get_user_by_username(username)
    if not user or not verify_password(password, user.hashed_password):
        raise InvalidCredentialsError()
    return user"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        test_cases.push(SemanticTestCase {
            query: "JWT token verification and decoding".to_string(),
            relevant_code_ids: vec![jwt_verify_id],
            category: "authentication".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "check if authentication token is valid and not expired".to_string(),
            relevant_code_ids: vec![jwt_verify_id],
            category: "authentication".to_string(),
        });

        // ==========================================================
        // Category: Database - Target and Distractors
        // ==========================================================

        // TARGET: Database session with transaction
        let db_session_id = uuid::Uuid::new_v4();
        nodes.push(CodeNode {
            id: db_session_id,
            kind: NodeKind::Function {
                signature: "async def get_session() -> AsyncGenerator[AsyncSession, None]"
                    .to_string(),
                is_async: true,
                decorators: vec![],
            },
            name: "get_session".to_string(),
            qualified_name: "db.session.get_session".to_string(),
            file_path: PathBuf::from("db/session.py"),
            span: Span {
                start_byte: 0,
                end_byte: 300,
                start_line: 1,
                end_line: 12,
            },
            source_code: r#"async def get_session() -> AsyncGenerator[AsyncSession, None]:
    async with async_session() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Database engine creation
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def create_engine(url: str) -> Engine".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "create_engine".to_string(),
            qualified_name: "db.engine.create_engine".to_string(),
            file_path: PathBuf::from("db/engine.py"),
            span: Span {
                start_byte: 0,
                end_byte: 200,
                start_line: 1,
                end_line: 8,
            },
            source_code: r#"def create_engine(url: str) -> Engine:
    return sqlalchemy.create_engine(url, pool_size=10)"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Raw SQL query execution
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "async def execute_raw_query(sql: str, params: dict) -> list"
                    .to_string(),
                is_async: true,
                decorators: vec![],
            },
            name: "execute_raw_query".to_string(),
            qualified_name: "db.utils.execute_raw_query".to_string(),
            file_path: PathBuf::from("db/utils.py"),
            span: Span {
                start_byte: 0,
                end_byte: 250,
                start_line: 1,
                end_line: 10,
            },
            source_code: r#"async def execute_raw_query(sql: str, params: dict) -> list:
    async with engine.connect() as conn:
        result = await conn.execute(text(sql), params)
        return result.fetchall()"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        test_cases.push(SemanticTestCase {
            query: "database session context manager with automatic transaction".to_string(),
            relevant_code_ids: vec![db_session_id],
            category: "database".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "SQLAlchemy async session factory with commit and rollback".to_string(),
            relevant_code_ids: vec![db_session_id],
            category: "database".to_string(),
        });

        // ==========================================================
        // Category: Data Processing - Target and Distractors
        // ==========================================================

        // TARGET: Batch processor
        let batch_processor_id = uuid::Uuid::new_v4();
        nodes.push(CodeNode {
            id: batch_processor_id,
            kind: NodeKind::Function {
                signature:
                    "async def run_in_batches(items: List[T], batch_size: int, fn: Callable)"
                        .to_string(),
                is_async: true,
                decorators: vec![],
            },
            name: "run_in_batches".to_string(),
            qualified_name: "utils.async_utils.run_in_batches".to_string(),
            file_path: PathBuf::from("utils/async_utils.py"),
            span: Span {
                start_byte: 0,
                end_byte: 350,
                start_line: 1,
                end_line: 15,
            },
            source_code:
                r#"async def run_in_batches(items: List[T], batch_size: int, fn: Callable):
    results = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        batch_results = await asyncio.gather(*[fn(item) for item in batch])
        results.extend(batch_results)
    return results"#
                    .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Single item processor
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "async def process_item(item: dict) -> dict".to_string(),
                is_async: true,
                decorators: vec![],
            },
            name: "process_item".to_string(),
            qualified_name: "processors.item.process_item".to_string(),
            file_path: PathBuf::from("processors/item.py"),
            span: Span {
                start_byte: 0,
                end_byte: 200,
                start_line: 1,
                end_line: 8,
            },
            source_code: r#"async def process_item(item: dict) -> dict:
    transformed = transform(item)
    validated = validate(transformed)
    return validated"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Data serialization
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def serialize_batch(items: List[dict]) -> bytes".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "serialize_batch".to_string(),
            qualified_name: "utils.serialization.serialize_batch".to_string(),
            file_path: PathBuf::from("utils/serialization.py"),
            span: Span {
                start_byte: 0,
                end_byte: 180,
                start_line: 1,
                end_line: 6,
            },
            source_code: r#"def serialize_batch(items: List[dict]) -> bytes:
    return msgpack.packb(items)"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        test_cases.push(SemanticTestCase {
            query: "parallel batch processing with async gather".to_string(),
            relevant_code_ids: vec![batch_processor_id],
            category: "data_processing".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "process large collection in chunks concurrently".to_string(),
            relevant_code_ids: vec![batch_processor_id],
            category: "data_processing".to_string(),
        });

        // ==========================================================
        // Category: Retry Logic - Target and Distractors
        // ==========================================================

        // TARGET: Exponential backoff retry
        let retry_id = uuid::Uuid::new_v4();
        nodes.push(CodeNode {
            id: retry_id,
            kind: NodeKind::Function {
                signature: "def with_retry(max_attempts: int = 3, backoff_factor: float = 2.0)"
                    .to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "with_retry".to_string(),
            qualified_name: "utils.resilience.with_retry".to_string(),
            file_path: PathBuf::from("utils/resilience.py"),
            span: Span {
                start_byte: 0,
                end_byte: 450,
                start_line: 1,
                end_line: 20,
            },
            source_code: r#"def with_retry(max_attempts: int = 3, backoff_factor: float = 2.0):
    def decorator(func):
        def wrapper(*args, **kwargs):
            delay = 1.0
            for attempt in range(max_attempts):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_attempts - 1:
                        raise
                    time.sleep(delay)
                    delay *= backoff_factor
        return wrapper
    return decorator"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Simple retry without backoff
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Function {
                signature: "def retry_once(func: Callable)".to_string(),
                is_async: false,
                decorators: vec![],
            },
            name: "retry_once".to_string(),
            qualified_name: "utils.helpers.retry_once".to_string(),
            file_path: PathBuf::from("utils/helpers.py"),
            span: Span {
                start_byte: 0,
                end_byte: 150,
                start_line: 1,
                end_line: 7,
            },
            source_code: r#"def retry_once(func: Callable):
    try:
        return func()
    except Exception:
        return func()"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        // DISTRACTOR: Circuit breaker (different pattern)
        nodes.push(CodeNode {
            id: uuid::Uuid::new_v4(),
            kind: NodeKind::Class {
                bases: vec![],
                decorators: vec![],
            },
            name: "CircuitBreaker".to_string(),
            qualified_name: "utils.resilience.CircuitBreaker".to_string(),
            file_path: PathBuf::from("utils/resilience.py"),
            span: Span {
                start_byte: 500,
                end_byte: 800,
                start_line: 25,
                end_line: 45,
            },
            source_code: r#"class CircuitBreaker:
    def __init__(self, failure_threshold: int = 5):
        self.failures = 0
        self.threshold = failure_threshold
        self.state = "closed"

    def call(self, func):
        if self.state == "open":
            raise CircuitOpenError()"#
                .to_string(),
            docstring: None,
            parsed_docstring: None,
            file_hash: "abc123".to_string(),
            comments: None,
            chunks: Vec::new(),
            branch_tag: code_grapher_core::BranchTag::default(),
            commit_sha: None,
            remote_url: None,
            contract: None,
        });

        test_cases.push(SemanticTestCase {
            query: "exponential backoff retry decorator".to_string(),
            relevant_code_ids: vec![retry_id],
            category: "error_handling".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "retry failed operations with increasing delay".to_string(),
            relevant_code_ids: vec![retry_id],
            category: "error_handling".to_string(),
        });

        // ==========================================================
        // More generic "hard" queries that require semantic understanding
        // ==========================================================

        test_cases.push(SemanticTestCase {
            query: "find where email strings are checked for correctness".to_string(),
            relevant_code_ids: vec![email_validator_id],
            category: "validation".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "function that handles server errors and returns JSON".to_string(),
            relevant_code_ids: vec![error_handler_id],
            category: "error_handling".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "cache function results with expiration time".to_string(),
            relevant_code_ids: vec![cache_decorator_id],
            category: "caching".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "verify user session token is not expired".to_string(),
            relevant_code_ids: vec![jwt_verify_id],
            category: "authentication".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "database connection with automatic rollback on failure".to_string(),
            relevant_code_ids: vec![db_session_id],
            category: "database".to_string(),
        });

        test_cases.push(SemanticTestCase {
            query: "split work into smaller chunks for concurrent execution".to_string(),
            relevant_code_ids: vec![batch_processor_id],
            category: "data_processing".to_string(),
        });

        (nodes, test_cases)
    }

    /// Simulate LLM-generated description for a code node
    fn get_code_with_description(node: &CodeNode) -> String {
        // This simulates what an LLM would generate as a description
        // In the real implementation, this would come from actual LLM calls
        let description = match node.name.as_str() {
            // TARGET functions get rich semantic descriptions
            "validate_email_format" => "Validates email address format using regex pattern matching. Returns true if the email string matches the standard email format with username, domain, and TLD. Checks for proper @ symbol placement and domain structure.",
            "global_exception_handler" => "Global exception handler for FastAPI that catches all unhandled exceptions, logs them with full traceback, and returns a standardized JSON error response with 500 status code. Prevents exposing internal error details to clients.",
            "ttl_cache" => "Decorator that caches function results with configurable time-to-live (TTL) expiration. Stores results in memory dictionary and returns cached values for repeated calls with same arguments until the TTL expires.",
            "decode_jwt" => "Decodes and validates JWT authentication token using HS256 algorithm. Checks expiration timestamp and raises specific errors for expired or invalid tokens. Returns the decoded payload dictionary.",
            "get_session" => "Async context manager that provides SQLAlchemy database session with automatic transaction management. Commits changes on successful completion, rolls back on any exception. Used as dependency injection for database operations.",
            "run_in_batches" => "Processes large collections in configurable batches using asyncio.gather for parallel execution. Prevents memory issues and rate limiting problems with large datasets by chunking the work.",
            "with_retry" => "Implements exponential backoff retry decorator for unreliable operations. Waits exponentially longer between retries (delay multiplied by backoff_factor each attempt) before giving up after max_attempts.",

            // DISTRACTOR functions get minimal or misleading descriptions
            // (in real scenario, these would also have descriptions but less relevant to queries)
            "format_email_address" => "Concatenates name and domain into email address string format.",
            "send_email" => "Sends email message via SMTP server using aiosmtplib.",
            "render_email_template" => "Renders Jinja2 template with provided context dictionary.",
            "log_exception" => "Logs exception message with context to logger.",
            "format_error_response" => "Creates error response dictionary from status code and message.",
            "clear_all_caches" => "Clears all registered cache instances.",
            "get_cache_stats" => "Returns cache hit/miss statistics dictionary.",
            "get_redis_connection" => "Creates async Redis connection from URL.",
            "create_access_token" => "Creates new JWT access token with user ID and expiration.",
            "hash_password" => "Hashes password using bcrypt algorithm.",
            "authenticate_user" => "Authenticates user by username and password.",
            "create_engine" => "Creates SQLAlchemy database engine with connection pool.",
            "execute_raw_query" => "Executes raw SQL query with parameters.",
            "process_item" => "Transforms and validates single item dictionary.",
            "serialize_batch" => "Serializes list of dictionaries to msgpack bytes.",
            "retry_once" => "Retries function once on failure.",
            "CircuitBreaker" => "Circuit breaker pattern implementation for fault tolerance.",
            _ => ""
        };

        let mut parts = vec![node.to_embedding_text()];
        if !description.is_empty() {
            parts.push(description.to_string());
        }
        parts.join("\n")
    }
}

/// Cosine similarity between two vectors
fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a > 0.0 && norm_b > 0.0 {
        dot / (norm_a * norm_b)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((cosine_similarity(&a, &b) - 1.0).abs() < 0.001);

        let c = vec![0.0, 1.0, 0.0];
        assert!(cosine_similarity(&a, &c).abs() < 0.001);
    }

    #[test]
    fn test_generate_test_data() {
        let (nodes, cases) = SemanticBenchmarkCommand::generate_test_data();
        assert!(!nodes.is_empty());
        assert!(!cases.is_empty());

        // All relevant IDs should exist in nodes
        let node_ids: std::collections::HashSet<_> = nodes.iter().map(|n| n.id).collect();
        for case in &cases {
            for id in &case.relevant_code_ids {
                assert!(node_ids.contains(id), "Missing node for test case");
            }
        }
    }
}
