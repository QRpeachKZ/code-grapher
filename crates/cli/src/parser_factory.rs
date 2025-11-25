use anyhow::Result;
use code_grapher_core::Parser;
use code_grapher_parser::{PythonParser, RustParser};
use std::path::Path;

/// Multi-language parser factory that selects the appropriate parser based on file extension
pub struct ParserFactory;

impl ParserFactory {
    /// Create a parser for the given file extension
    pub fn create_parser(extension: &str) -> Result<Box<dyn Parser>> {
        match extension {
            "py" => Ok(Box::new(PythonParser::new()?)),
            "rs" => Ok(Box::new(RustParser::new()?)),
            _ => Err(anyhow::anyhow!(
                "Unsupported file type: .{}. Supported: py, rs",
                extension
            )),
        }
    }

    /// Get file extension from path
    pub fn get_extension(path: &Path) -> Option<String> {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|s| s.to_string())
    }

    /// Check if file is supported
    pub fn is_supported(path: &Path) -> bool {
        if let Some(ext) = Self::get_extension(path) {
            matches!(ext.as_str(), "py" | "rs")
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_supported_extensions() {
        assert!(ParserFactory::is_supported(Path::new("test.py")));
        assert!(ParserFactory::is_supported(Path::new("main.rs")));
        assert!(!ParserFactory::is_supported(Path::new("file.js")));
        assert!(!ParserFactory::is_supported(Path::new("README")));
    }

    #[test]
    fn test_get_extension() {
        assert_eq!(
            ParserFactory::get_extension(Path::new("test.py")),
            Some("py".to_string())
        );
        assert_eq!(
            ParserFactory::get_extension(Path::new("main.rs")),
            Some("rs".to_string())
        );
        assert_eq!(ParserFactory::get_extension(Path::new("README")), None);
    }
}
