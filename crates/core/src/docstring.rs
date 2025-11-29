use serde::{Deserialize, Serialize};

/// Parsed docstring with structured components
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ParsedDocstring {
    /// Original raw docstring text
    pub raw: String,

    /// First line / short summary
    pub summary: String,

    /// Extended description (paragraphs after summary)
    pub description: Option<String>,

    /// Parameter documentation
    pub params: Vec<ParamDoc>,

    /// Return value documentation
    pub returns: Option<ReturnDoc>,

    /// Exceptions/errors that can be raised
    pub raises: Vec<RaisesDoc>,

    /// Code examples (>>> blocks or ```python blocks)
    pub examples: Vec<ExampleDoc>,

    /// Other sections (Notes, Warnings, See Also, etc.)
    pub sections: Vec<SectionDoc>,

    /// Detected docstring style
    pub style: DocstringStyle,
}

impl ParsedDocstring {
    /// Create a new empty parsed docstring with the given raw text
    pub fn new(raw: String) -> Self {
        Self {
            raw,
            ..Default::default()
        }
    }
}

/// Parameter documentation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParamDoc {
    /// Parameter name
    pub name: String,

    /// Type hint from docstring (not signature)
    pub type_hint: Option<String>,

    /// Parameter description
    pub description: String,

    /// Whether the parameter is optional
    pub is_optional: bool,

    /// Default value if mentioned in description
    pub default_value: Option<String>,
}

impl ParamDoc {
    /// Create a new parameter documentation
    pub fn new(name: String, description: String) -> Self {
        Self {
            name,
            type_hint: None,
            description,
            is_optional: false,
            default_value: None,
        }
    }
}

/// Return value documentation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReturnDoc {
    /// Type hint from docstring
    pub type_hint: Option<String>,

    /// Return value description
    pub description: String,
}

impl ReturnDoc {
    /// Create a new return documentation
    pub fn new(description: String) -> Self {
        Self {
            type_hint: None,
            description,
        }
    }
}

/// Exception/error documentation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaisesDoc {
    /// Exception type (ValueError, TypeError, etc.)
    pub exception_type: String,

    /// Description of when this exception is raised
    pub description: String,
}

impl RaisesDoc {
    /// Create a new raises documentation
    pub fn new(exception_type: String, description: String) -> Self {
        Self {
            exception_type,
            description,
        }
    }
}

/// Code example documentation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExampleDoc {
    /// Example code
    pub code: String,

    /// Expected output (for >>> style examples)
    pub output: Option<String>,

    /// Description/context before the example
    pub description: Option<String>,
}

impl ExampleDoc {
    /// Create a new example documentation
    pub fn new(code: String) -> Self {
        Self {
            code,
            output: None,
            description: None,
        }
    }
}

/// Generic documentation section
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SectionDoc {
    /// Section title (Notes, Warning, See Also, etc.)
    pub title: String,

    /// Section content
    pub content: String,
}

impl SectionDoc {
    /// Create a new section documentation
    pub fn new(title: String, content: String) -> Self {
        Self { title, content }
    }
}

/// Docstring style/convention
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub enum DocstringStyle {
    /// Google Python Style Guide format
    Google,

    /// NumPy/SciPy documentation format
    NumPy,

    /// Sphinx reStructuredText format
    Sphinx,

    /// Epytext format (legacy @param style)
    Epytext,

    /// Unknown or unstructured format
    #[default]
    Unknown,
}
