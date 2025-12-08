//! CRAG (Corrective RAG) module for enhanced retrieval.
//!
//! This module implements Corrective Retrieval-Augmented Generation (CRAG),
//! which validates search results and applies corrective actions when
//! results are deemed irrelevant or insufficient.
//!
//! # Overview
//!
//! CRAG enhances standard RAG retrieval by:
//! 1. **Validating** search results for relevance to the query
//! 2. **Filtering** low-quality or irrelevant results
//! 3. **Refining** queries when initial results are poor
//! 4. **Expanding** searches with related queries when needed
//!
//! # Architecture
//!
//! ```text
//! Query -> [Validator] -> Relevant?
//!              |              |
//!              |         Yes: Return results
//!              |              |
//!              |         No:  -> [Corrector] -> Refined query
//!              |                                    |
//!              |                               -> Retry search
//!              |                                    |
//!              +------------------------------------+
//! ```
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_retriever::crag::{CragConfig, CragResult, ValidationMethod};
//!
//! // Configure CRAG
//! let config = CragConfig::default()
//!     .with_validation_method(ValidationMethod::Hybrid)
//!     .with_relevance_threshold(0.5);
//!
//! // Use with retriever (future implementation)
//! let result: CragResult = crag_retriever.search(&config, "error handling").await?;
//!
//! if result.is_success() {
//!     println!("Found {} relevant results", result.result_count());
//! }
//! ```
//!
//! # Validation Methods
//!
//! - **Rule-based**: Fast heuristic validation using keyword matching and
//!   semantic similarity thresholds. No external dependencies.
//!
//! - **LLM-based**: Accurate validation using a language model to assess
//!   query-result relevance. Requires LLM API access.
//!
//! - **Hybrid**: Combines both approaches. Uses fast rule-based validation
//!   first, escalating uncertain cases to LLM validation.
//!
//! # Corrective Actions
//!
//! When validation fails, CRAG can apply various corrective actions:
//!
//! - **Query refinement**: Rewrite ambiguous queries to be more specific
//! - **Search expansion**: Generate related queries to broaden the search
//! - **Result filtering**: Remove low-relevance results
//! - **Confidence adjustment**: Lower reported confidence for uncertain results
//!
//! # Module Structure
//!
//! - [`config`]: Configuration types (`CragConfig`, `ValidationMethod`)
//! - [`types`]: Core types (`CragResult`, `ValidationStatus`, `CorrectiveAction`)
//! - [`validator`]: Result validation implementations
//! - [`corrector`]: Corrective action implementations
//! - [`query_refiner`]: Query refinement logic

mod config;
mod corrector;
mod query_refiner;
mod types;
mod validator;

pub use config::{CragConfig, ValidationMethod};
pub use corrector::{CragCorrector, Retriever};
pub use query_refiner::QueryRefiner;
pub use types::{CorrectiveAction, CragMetadata, CragResult, ValidationStatus};
pub use validator::{CragValidator, LlmValidator};
