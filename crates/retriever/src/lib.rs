pub mod crag;
pub mod fusion;
pub mod graph_enhanced;
pub mod hybrid;
pub mod pipeline;
pub mod ranking;
pub mod rerank_signals;
pub mod rerank_strategy;
pub mod reranker;
pub mod semantic;

pub use fusion::ReciprocalRankFusion;
pub use graph_enhanced::GraphEnhancedRetriever;
pub use hybrid::HybridSearch;
pub use pipeline::{PipelineConfig, RetrievalFeedback, RetrievalPipeline, SimplePipeline};
pub use ranking::ResultRanker;
pub use rerank_signals::RerankSignals;
pub use rerank_strategy::{RerankDecision, RerankStrategy, AUTO_RERANK_THRESHOLD};
#[cfg(feature = "local")]
pub use reranker::{CandleReranker, ModelConfig};
pub use reranker::{MockReranker, Reranker};
pub use semantic::SemanticSearch;

// CRAG (Corrective RAG) exports
pub use crag::{
    CorrectiveAction, CragConfig, CragCorrector, CragMetadata, CragResult, CragValidator,
    QueryRefiner, Retriever as CragRetriever, ValidationMethod, ValidationStatus,
};
