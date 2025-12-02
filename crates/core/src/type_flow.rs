//! Type Flow Tracking Module
//!
//! Tracks how types flow through function calls and transformations in the codebase.
//! This enables understanding data flow patterns and type transformations.

use crate::entities::{TransformMechanism, TypeOrigin, TypeRef};
use crate::{CodeNode, NodeId, NodeKind};
use serde::{Deserialize, Serialize};

/// A type flow edge representing how a type is transformed or passed
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TypeFlowEdge {
    /// Source node ID
    pub from_node: NodeId,
    /// Target node ID
    pub to_node: NodeId,
    /// Input type
    pub input_type: TypeRef,
    /// Output type
    pub output_type: TypeRef,
    /// How the transformation occurs
    pub mechanism: TransformMechanism,
}

/// A type flow path showing a chain of transformations
#[derive(Debug, Clone)]
pub struct TypeFlowPath {
    /// The steps in the path
    pub steps: Vec<TypeFlowStep>,
    /// Total number of transformations
    pub transform_count: usize,
}

/// A single step in a type flow path
#[derive(Debug, Clone)]
pub struct TypeFlowStep {
    /// The node at this step
    pub node_name: String,
    /// The node ID
    pub node_id: NodeId,
    /// The type at this step
    pub type_name: String,
    /// How we got here (if not the first step)
    pub mechanism: Option<TransformMechanism>,
}

/// Type flow analysis result
#[derive(Debug, Clone)]
pub struct TypeFlowAnalysis {
    /// Input types to a function/method
    pub input_types: Vec<TypeRef>,
    /// Output type
    pub output_type: Option<TypeRef>,
    /// Internal type transformations
    pub transformations: Vec<TypeFlowEdge>,
    /// Type-based callers (functions that call this with specific types)
    pub typed_callers: Vec<TypedCaller>,
    /// Type-based callees (functions called that expect specific types)
    pub typed_callees: Vec<TypedCallee>,
}

/// A caller with type information
#[derive(Debug, Clone)]
pub struct TypedCaller {
    /// The calling node
    pub node_id: NodeId,
    /// The calling node name
    pub node_name: String,
    /// Types passed as arguments
    pub argument_types: Vec<TypeRef>,
}

/// A callee with type information
#[derive(Debug, Clone)]
pub struct TypedCallee {
    /// The called node
    pub node_id: NodeId,
    /// The called node name
    pub node_name: String,
    /// Types expected as parameters
    pub parameter_types: Vec<TypeRef>,
    /// Return type
    pub return_type: Option<TypeRef>,
}

/// Type extractor for parsing type information from source code
pub struct TypeExtractor;

impl TypeExtractor {
    /// Extract parameter types from a function signature
    pub fn extract_param_types(signature: &str) -> Vec<TypeRef> {
        let mut types = Vec::new();

        // Simple regex-free parsing for common patterns
        // Format: "def func(param: Type, param2: Type2)" or "fn func(param: Type)"

        // Find the parameter section
        let start = signature.find('(');
        let end = signature.rfind(')');

        if let (Some(start), Some(end)) = (start, end) {
            let params = &signature[start + 1..end];

            // Split by comma, accounting for generics
            for param in Self::split_params(params) {
                let param = param.trim();

                // Look for type annotation after ':'
                if let Some(colon_pos) = param.find(':') {
                    let type_part = param[colon_pos + 1..].trim();
                    // Remove default values
                    let type_name = type_part.split('=').next().unwrap_or(type_part).trim();

                    if !type_name.is_empty() {
                        types.push(Self::parse_type_ref(type_name));
                    }
                }
            }
        }

        types
    }

    /// Extract return type from a function signature
    pub fn extract_return_type(signature: &str) -> Option<TypeRef> {
        // Look for -> in the signature
        if let Some(arrow_pos) = signature.find("->") {
            let return_part = signature[arrow_pos + 2..].trim();
            // Remove trailing : if present (Python syntax artifact)
            let return_type = return_part.trim_end_matches(':').trim();

            if !return_type.is_empty() && return_type != "None" {
                return Some(Self::parse_type_ref(return_type));
            }
        }

        None
    }

    /// Parse a type string into a TypeRef
    pub fn parse_type_ref(type_str: &str) -> TypeRef {
        let type_str = type_str.trim();

        // Check for generic types like List[int], Dict[str, Any], Optional[User]
        if let Some(bracket_start) = type_str.find('[') {
            if let Some(bracket_end) = type_str.rfind(']') {
                let base_type = type_str[..bracket_start].trim();
                let params_str = &type_str[bracket_start + 1..bracket_end];

                let parameters: Vec<TypeRef> = Self::split_params(params_str)
                    .iter()
                    .map(|p| Self::parse_type_ref(p))
                    .collect();

                return TypeRef {
                    name: type_str.to_string(),
                    qualified_name: None,
                    defined_in: Self::infer_type_origin(base_type),
                    is_generic: true,
                    parameters,
                };
            }
        }

        // Simple type
        TypeRef {
            name: type_str.to_string(),
            qualified_name: None,
            defined_in: Self::infer_type_origin(type_str),
            is_generic: false,
            parameters: Vec::new(),
        }
    }

    /// Split parameters handling nested brackets
    fn split_params(params: &str) -> Vec<String> {
        let mut result = Vec::new();
        let mut current = String::new();
        let mut bracket_depth = 0;

        for ch in params.chars() {
            match ch {
                '[' | '(' | '{' => {
                    bracket_depth += 1;
                    current.push(ch);
                }
                ']' | ')' | '}' => {
                    bracket_depth -= 1;
                    current.push(ch);
                }
                ',' if bracket_depth == 0 => {
                    if !current.trim().is_empty() {
                        result.push(current.trim().to_string());
                    }
                    current = String::new();
                }
                _ => {
                    current.push(ch);
                }
            }
        }

        if !current.trim().is_empty() {
            result.push(current.trim().to_string());
        }

        result
    }

    /// Infer the origin of a type
    fn infer_type_origin(type_name: &str) -> Option<TypeOrigin> {
        // Python stdlib types
        let python_stdlib = [
            "int",
            "str",
            "float",
            "bool",
            "bytes",
            "list",
            "dict",
            "set",
            "tuple",
            "List",
            "Dict",
            "Set",
            "Tuple",
            "Optional",
            "Union",
            "Any",
            "Callable",
            "Iterable",
            "Iterator",
            "Generator",
            "Sequence",
            "Mapping",
            "Type",
            "TypeVar",
            "Generic",
            "Protocol",
        ];

        // Rust stdlib types
        let rust_stdlib = [
            "String", "Vec", "HashMap", "HashSet", "Option", "Result", "Box", "Rc", "Arc",
            "RefCell", "Cell", "Mutex", "RwLock", "i8", "i16", "i32", "i64", "i128", "isize", "u8",
            "u16", "u32", "u64", "u128", "usize", "f32", "f64", "bool", "char", "&str",
        ];

        let base_name = type_name.split('[').next().unwrap_or(type_name);
        let base_name = base_name.split('<').next().unwrap_or(base_name);

        if python_stdlib.contains(&base_name) {
            return Some(TypeOrigin {
                module: "builtins".to_string(),
                library: None,
                is_stdlib: true,
            });
        }

        if rust_stdlib.contains(&base_name) {
            return Some(TypeOrigin {
                module: "std".to_string(),
                library: None,
                is_stdlib: true,
            });
        }

        None
    }
}

/// Type flow analyzer
pub struct TypeFlowAnalyzer;

impl TypeFlowAnalyzer {
    /// Analyze type flow for a node
    pub fn analyze_node(node: &CodeNode) -> TypeFlowAnalysis {
        let (input_types, output_type) = match &node.kind {
            NodeKind::Function { signature, .. } | NodeKind::Method { signature, .. } => {
                let inputs = TypeExtractor::extract_param_types(signature);
                let output = TypeExtractor::extract_return_type(signature);
                (inputs, output)
            }
            _ => (Vec::new(), None),
        };

        TypeFlowAnalysis {
            input_types,
            output_type,
            transformations: Vec::new(),
            typed_callers: Vec::new(),
            typed_callees: Vec::new(),
        }
    }

    /// Format type flow analysis for display
    pub fn format_analysis(node: &CodeNode, analysis: &TypeFlowAnalysis) -> String {
        let mut output = format!("📊 Type Flow Analysis: {}\n", node.qualified_name);
        output.push_str(&format!(
            "Location: {}:{}\n\n",
            node.file_path.display(),
            node.span.start_line
        ));

        // Input types
        if !analysis.input_types.is_empty() {
            output.push_str("Input Types:\n");
            for (i, type_ref) in analysis.input_types.iter().enumerate() {
                output.push_str(&format!("  {}. {}", i + 1, type_ref.name));
                if type_ref.is_generic {
                    output.push_str(" (generic)");
                }
                if let Some(ref origin) = type_ref.defined_in {
                    if origin.is_stdlib {
                        output.push_str(" [stdlib]");
                    }
                }
                output.push('\n');
            }
            output.push('\n');
        }

        // Output type
        if let Some(ref output_type) = analysis.output_type {
            output.push_str(&format!("Return Type: {}", output_type.name));
            if output_type.is_generic {
                output.push_str(" (generic)");
            }
            if let Some(ref origin) = output_type.defined_in {
                if origin.is_stdlib {
                    output.push_str(" [stdlib]");
                }
            }
            output.push_str("\n\n");
        }

        // Type transformations summary
        if !analysis.input_types.is_empty() || analysis.output_type.is_some() {
            output.push_str("Type Signature: ");
            let inputs: Vec<_> = analysis
                .input_types
                .iter()
                .map(|t| t.name.as_str())
                .collect();
            output.push_str(&format!(
                "({}) -> {}\n",
                inputs.join(", "),
                analysis
                    .output_type
                    .as_ref()
                    .map(|t| t.name.as_str())
                    .unwrap_or("None")
            ));
        }

        output
    }
}

/// Type compatibility checker
pub struct TypeCompatibility;

impl TypeCompatibility {
    /// Check if two types are compatible (simplified)
    pub fn are_compatible(type_a: &TypeRef, type_b: &TypeRef) -> bool {
        // Exact match
        if type_a.name == type_b.name {
            return true;
        }

        // Any type is compatible with everything
        if type_a.name == "Any" || type_b.name == "Any" {
            return true;
        }

        // Optional[T] is compatible with T and None
        if type_a.name.starts_with("Optional[") {
            if let Some(inner) = type_a.parameters.first() {
                if inner.name == type_b.name || type_b.name == "None" {
                    return true;
                }
            }
        }

        if type_b.name.starts_with("Optional[") {
            if let Some(inner) = type_b.parameters.first() {
                if inner.name == type_a.name || type_a.name == "None" {
                    return true;
                }
            }
        }

        // Union types
        if type_a.name.starts_with("Union[") {
            for param in &type_a.parameters {
                if Self::are_compatible(param, type_b) {
                    return true;
                }
            }
        }

        false
    }

    /// Get compatibility score (0.0 to 1.0)
    pub fn compatibility_score(type_a: &TypeRef, type_b: &TypeRef) -> f32 {
        if type_a.name == type_b.name {
            return 1.0;
        }

        if type_a.name == "Any" || type_b.name == "Any" {
            return 0.5;
        }

        if Self::are_compatible(type_a, type_b) {
            return 0.8;
        }

        // Check for base type compatibility (e.g., List[int] vs List[str])
        let base_a = type_a.name.split('[').next().unwrap_or(&type_a.name);
        let base_b = type_b.name.split('[').next().unwrap_or(&type_b.name);

        if base_a == base_b {
            return 0.6;
        }

        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_param_types_python() {
        let sig =
            "def process(user: User, count: int, options: Optional[Dict[str, Any]]) -> Result";
        let types = TypeExtractor::extract_param_types(sig);

        assert_eq!(types.len(), 3);
        assert_eq!(types[0].name, "User");
        assert_eq!(types[1].name, "int");
        assert_eq!(types[2].name, "Optional[Dict[str, Any]]");
        assert!(types[2].is_generic);
    }

    #[test]
    fn test_extract_param_types_rust() {
        let sig = "fn process(user: User, count: i32, options: Option<HashMap<String, Value>>) -> Result<()>";
        let types = TypeExtractor::extract_param_types(sig);

        assert_eq!(types.len(), 3);
        assert_eq!(types[0].name, "User");
        assert_eq!(types[1].name, "i32");
    }

    #[test]
    fn test_extract_return_type() {
        let sig = "def process(data: str) -> Dict[str, int]";
        let return_type = TypeExtractor::extract_return_type(sig);

        assert!(return_type.is_some());
        let rt = return_type.unwrap();
        assert_eq!(rt.name, "Dict[str, int]");
        assert!(rt.is_generic);
    }

    #[test]
    fn test_extract_return_type_rust() {
        let sig = "fn process(data: &str) -> Result<Vec<User>, Error>";
        let return_type = TypeExtractor::extract_return_type(sig);

        assert!(return_type.is_some());
        let rt = return_type.unwrap();
        assert!(rt.name.contains("Result"));
    }

    #[test]
    fn test_type_compatibility() {
        let int_type = TypeRef {
            name: "int".to_string(),
            qualified_name: None,
            defined_in: None,
            is_generic: false,
            parameters: Vec::new(),
        };

        let optional_int = TypeRef {
            name: "Optional[int]".to_string(),
            qualified_name: None,
            defined_in: None,
            is_generic: true,
            parameters: vec![int_type.clone()],
        };

        assert!(TypeCompatibility::are_compatible(&int_type, &int_type));
        assert!(TypeCompatibility::are_compatible(&optional_int, &int_type));
    }

    #[test]
    fn test_parse_type_ref_simple() {
        let type_ref = TypeExtractor::parse_type_ref("User");
        assert_eq!(type_ref.name, "User");
        assert!(!type_ref.is_generic);
    }

    #[test]
    fn test_parse_type_ref_generic() {
        let type_ref = TypeExtractor::parse_type_ref("List[int]");
        assert_eq!(type_ref.name, "List[int]");
        assert!(type_ref.is_generic);
        assert_eq!(type_ref.parameters.len(), 1);
        assert_eq!(type_ref.parameters[0].name, "int");
    }

    #[test]
    fn test_stdlib_detection() {
        let type_ref = TypeExtractor::parse_type_ref("Dict[str, Any]");
        assert!(type_ref.defined_in.is_some());
        assert!(type_ref.defined_in.as_ref().unwrap().is_stdlib);
    }
}
