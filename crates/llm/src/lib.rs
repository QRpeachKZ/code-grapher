//! LLM integration for code description generation.
//!
//! This crate provides implementations of the `DescriptionGenerator` trait
//! for various LLM providers (Anthropic, OpenAI, Ollama, local).
//!
//! # Example
//!
//! ```rust,ignore
//! use code_grapher_llm::{create_generator, AnthropicGenerator};
//! use code_grapher_core::LLMConfig;
//!
//! let config = LLMConfig::default();
//! let generator = create_generator(&config).await?;
//! let description = generator.generate(&chunk, Some("context")).await?;
//! ```

pub mod anthropic;
pub mod generator;
pub mod ollama;
pub mod prompt;

pub use anthropic::AnthropicGenerator;
pub use generator::{create_generator, MockGenerator};
pub use ollama::{OllamaGenerator, OllamaProfile};
pub use prompt::DescriptionPrompt;
