#[cfg(test)]
mod tests {
    use crate::docstring::DocstringParser;
    use code_grapher_core::DocstringStyle;

    #[test]
    fn test_google_style_basic() {
        let docstring = r#"Calculate the total price with tax.

This function applies tax rate to the subtotal
and returns the final amount.

Args:
    subtotal: The pre-tax amount in dollars.
    tax_rate: Tax rate as decimal (e.g., 0.08 for 8%).
        Defaults to 0.0.
    currency: Currency code. Defaults to "USD".

Returns:
    The total amount including tax.

Raises:
    ValueError: If subtotal is negative.
    TypeError: If tax_rate is not a number.

Examples:
    >>> calculate_total(100, 0.08)
    108.0
    >>> calculate_total(50, tax_rate=0.1)
    55.0
"#;

        let parsed = DocstringParser::parse(docstring);

        assert_eq!(parsed.style, DocstringStyle::Google);
        assert_eq!(parsed.summary, "Calculate the total price with tax.");
        assert!(parsed.description.is_some());
        assert_eq!(parsed.params.len(), 3);
        assert_eq!(parsed.params[0].name, "subtotal");
        assert_eq!(parsed.params[1].name, "tax_rate");
        assert!(parsed.params[1].is_optional);
        assert_eq!(parsed.params[2].name, "currency");
        assert!(parsed.returns.is_some());
        assert_eq!(parsed.raises.len(), 2);
        assert_eq!(parsed.raises[0].exception_type, "ValueError");
        assert_eq!(parsed.examples.len(), 2);
    }

    #[test]
    fn test_numpy_style() {
        let docstring = r#"Calculate the total price with tax.

Parameters
----------
subtotal : float
    The pre-tax amount in dollars.
tax_rate : float, optional
    Tax rate as decimal. Default is 0.0.

Returns
-------
float
    The total amount including tax.

Raises
------
ValueError
    If subtotal is negative.
"#;

        let parsed = DocstringParser::parse(docstring);

        assert_eq!(parsed.style, DocstringStyle::NumPy);
        assert_eq!(parsed.summary, "Calculate the total price with tax.");
        assert_eq!(parsed.params.len(), 2);
        assert_eq!(parsed.params[0].name, "subtotal");
        assert_eq!(
            parsed.params[0].type_hint,
            Some("float".to_string())
        );
        assert_eq!(parsed.params[1].name, "tax_rate");
        assert!(parsed.params[1].is_optional);
        assert!(parsed.returns.is_some());
        assert_eq!(
            parsed.returns.as_ref().unwrap().type_hint,
            Some("float".to_string())
        );
        assert_eq!(parsed.raises.len(), 1);
    }

    #[test]
    fn test_sphinx_style() {
        let docstring = r#"Calculate the total price with tax.

:param subtotal: The pre-tax amount in dollars.
:type subtotal: float
:param tax_rate: Tax rate as decimal.
:returns: The total amount including tax.
:rtype: float
:raises ValueError: If subtotal is negative.
"#;

        let parsed = DocstringParser::parse(docstring);

        assert_eq!(parsed.style, DocstringStyle::Sphinx);
        assert_eq!(parsed.summary, "Calculate the total price with tax.");
        assert_eq!(parsed.params.len(), 2);
        assert_eq!(parsed.params[0].name, "subtotal");
        assert_eq!(
            parsed.params[0].type_hint,
            Some("float".to_string())
        );
        assert!(parsed.returns.is_some());
        assert_eq!(parsed.raises.len(), 1);
    }

    #[test]
    fn test_epytext_style() {
        let docstring = r#"Calculate the total price with tax.

@param subtotal: The pre-tax amount in dollars.
@param tax_rate: Tax rate as decimal.
@return: The total amount including tax.
@raise ValueError: If subtotal is negative.
"#;

        let parsed = DocstringParser::parse(docstring);

        assert_eq!(parsed.style, DocstringStyle::Epytext);
        assert_eq!(parsed.summary, "Calculate the total price with tax.");
        assert_eq!(parsed.params.len(), 2);
        assert!(parsed.returns.is_some());
        assert_eq!(parsed.raises.len(), 1);
    }

    #[test]
    fn test_style_detection() {
        assert_eq!(
            DocstringParser::detect_style("Args:\n    x: value"),
            DocstringStyle::Google
        );
        assert_eq!(
            DocstringParser::detect_style("Parameters\n----------"),
            DocstringStyle::NumPy
        );
        assert_eq!(
            DocstringParser::detect_style(":param x: value"),
            DocstringStyle::Sphinx
        );
        assert_eq!(
            DocstringParser::detect_style("@param x: value"),
            DocstringStyle::Epytext
        );
        assert_eq!(
            DocstringParser::detect_style("Just a simple description."),
            DocstringStyle::Unknown
        );
    }

    #[test]
    fn test_edge_cases() {
        // Empty docstring
        let parsed = DocstringParser::parse("");
        assert!(parsed.summary.is_empty());
        assert!(parsed.params.is_empty());

        // Only summary, no sections
        let parsed = DocstringParser::parse("Just a simple description.");
        assert_eq!(parsed.summary, "Just a simple description.");
        assert!(parsed.params.is_empty());
        assert!(parsed.returns.is_none());

        // Only summary with extra whitespace
        let parsed = DocstringParser::parse("   Summary line.   \n\n   ");
        assert_eq!(parsed.summary, "Summary line.");
    }

    #[test]
    fn test_google_multiline_param_description() {
        let docstring = r#"Test function.

Args:
    param1: This is a very long parameter description
        that spans multiple lines and should be
        properly concatenated.
    param2: Short description.
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.params.len(), 2);
        assert!(parsed.params[0]
            .description
            .contains("very long parameter description"));
        assert!(parsed.params[0].description.contains("concatenated"));
    }

    #[test]
    fn test_google_default_value_extraction() {
        let docstring = r#"Test function.

Args:
    x: Parameter defaults to 5.
    y: Parameter with default: 10.
    z: Optional parameter, defaults to None.
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.params.len(), 3);
        assert!(parsed.params[0].is_optional);
        assert_eq!(parsed.params[0].default_value, Some("5".to_string()));
        assert!(parsed.params[1].is_optional);
        assert_eq!(parsed.params[1].default_value, Some("10".to_string()));
        assert!(parsed.params[2].is_optional);
    }

    #[test]
    fn test_google_examples_with_output() {
        let docstring = r#"Test function.

Examples:
    >>> add(1, 2)
    3
    >>> add(5, 10)
    15
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.examples.len(), 2);
        assert!(parsed.examples[0].code.contains("add(1, 2)"));
    }

    #[test]
    fn test_numpy_optional_params() {
        let docstring = r#"Test function.

Parameters
----------
x : int
    Required parameter.
y : int, optional
    Optional parameter.
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.params.len(), 2);
        assert!(!parsed.params[0].is_optional);
        assert!(parsed.params[1].is_optional);
    }

    #[test]
    fn test_mixed_content() {
        let docstring = r#"Process user data and generate report.

This function handles various data formats
and produces a comprehensive report.

Args:
    data: Input data dictionary.
    format: Output format (json, csv, html).

Returns:
    Generated report as string.

Note:
    This function requires network access for validation.

Warning:
    Large datasets may take significant time to process.
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.style, DocstringStyle::Google);
        assert_eq!(parsed.params.len(), 2);
        assert!(parsed.returns.is_some());
        assert_eq!(parsed.sections.len(), 2);
        assert_eq!(parsed.sections[0].title, "Note");
        assert_eq!(parsed.sections[1].title, "Warning");
    }

    #[test]
    fn test_no_args_but_returns() {
        let docstring = r#"Get current timestamp.

Returns:
    Current Unix timestamp.
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.style, DocstringStyle::Google);
        assert_eq!(parsed.params.len(), 0);
        assert!(parsed.returns.is_some());
    }

    #[test]
    fn test_class_docstring() {
        let docstring = r#"User authentication manager.

Handles user login, logout, and session management.

Attributes:
    timeout: Session timeout in seconds.
    max_attempts: Maximum login attempts allowed.
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.summary, "User authentication manager.");
        assert!(parsed.description.is_some());
    }

    #[test]
    fn test_sphinx_multiple_params() {
        let docstring = r#"Process request.

:param str url: The URL to request.
:param dict headers: HTTP headers.
:param int timeout: Request timeout.
:returns: Response object.
:rtype: Response
"#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.style, DocstringStyle::Sphinx);
        assert_eq!(parsed.params.len(), 3);
    }

    #[test]
    fn test_fallback_multiline() {
        let docstring = r#"This is a simple docstring
with multiple lines but no
structured sections at all."#;

        let parsed = DocstringParser::parse(docstring);
        assert_eq!(parsed.style, DocstringStyle::Unknown);
        assert!(!parsed.summary.is_empty());
        assert!(parsed.description.is_some());
    }
}
