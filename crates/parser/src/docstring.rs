use code_grapher_core::{
    DocstringStyle, ExampleDoc, ParamDoc, ParsedDocstring, RaisesDoc, ReturnDoc, SectionDoc,
};

#[cfg(test)]
#[path = "docstring_tests.rs"]
mod docstring_tests;

/// Docstring parser supporting multiple Python conventions
pub struct DocstringParser;

impl DocstringParser {
    /// Parse raw docstring text into structured format
    pub fn parse(raw: &str) -> ParsedDocstring {
        if raw.trim().is_empty() {
            return ParsedDocstring::default();
        }

        let style = Self::detect_style(raw);
        let mut parsed = ParsedDocstring::new(raw.to_string());
        parsed.style = style.clone();

        match style {
            DocstringStyle::Google => Self::parse_google(raw, &mut parsed),
            DocstringStyle::NumPy => Self::parse_numpy(raw, &mut parsed),
            DocstringStyle::Sphinx => Self::parse_sphinx(raw, &mut parsed),
            DocstringStyle::Epytext => Self::parse_epytext(raw, &mut parsed),
            DocstringStyle::Unknown => Self::parse_fallback(raw, &mut parsed),
        }

        parsed
    }

    /// Detect docstring convention from content patterns
    fn detect_style(raw: &str) -> DocstringStyle {
        let lines: Vec<&str> = raw.lines().collect();

        // Check for Google style patterns
        if Self::has_google_sections(raw) {
            return DocstringStyle::Google;
        }

        // Check for NumPy style (sections with --- underlines)
        if Self::has_numpy_sections(&lines) {
            return DocstringStyle::NumPy;
        }

        // Check for Sphinx reST style (:param:, :returns:, etc.)
        if Self::has_sphinx_fields(raw) {
            return DocstringStyle::Sphinx;
        }

        // Check for Epytext style (@param, @return, etc.)
        if Self::has_epytext_fields(raw) {
            return DocstringStyle::Epytext;
        }

        DocstringStyle::Unknown
    }

    fn has_google_sections(raw: &str) -> bool {
        let google_sections = [
            "Args:",
            "Arguments:",
            "Parameters:",
            "Returns:",
            "Return:",
            "Yields:",
            "Yield:",
            "Raises:",
            "Raise:",
            "Examples:",
            "Example:",
            "Note:",
            "Notes:",
            "Warning:",
            "Warnings:",
        ];

        for section in &google_sections {
            if raw.contains(section) {
                return true;
            }
        }
        false
    }

    fn has_numpy_sections(lines: &[&str]) -> bool {
        for i in 0..lines.len().saturating_sub(1) {
            let current = lines[i].trim();
            let next = lines[i + 1].trim();

            // NumPy sections have underlines with dashes
            if !current.is_empty()
                && next.chars().all(|c| c == '-')
                && next.len() >= current.len().saturating_sub(3)
            {
                let section_lower = current.to_lowercase();
                if section_lower == "parameters"
                    || section_lower == "returns"
                    || section_lower == "yields"
                    || section_lower == "raises"
                    || section_lower == "see also"
                    || section_lower == "notes"
                    || section_lower == "examples"
                {
                    return true;
                }
            }
        }
        false
    }

    fn has_sphinx_fields(raw: &str) -> bool {
        let sphinx_patterns = [
            ":param ",
            ":type ",
            ":returns:",
            ":return:",
            ":rtype:",
            ":raises ",
            ":raise ",
        ];

        for pattern in &sphinx_patterns {
            if raw.contains(pattern) {
                return true;
            }
        }
        false
    }

    fn has_epytext_fields(raw: &str) -> bool {
        let epytext_patterns = ["@param ", "@type ", "@return", "@rtype", "@raise "];

        for pattern in &epytext_patterns {
            if raw.contains(pattern) {
                return true;
            }
        }
        false
    }

    /// Parse Google-style docstring
    fn parse_google(raw: &str, parsed: &mut ParsedDocstring) {
        let lines: Vec<&str> = raw.lines().collect();
        let mut i = 0;

        // Extract summary (first non-empty line)
        while i < lines.len() {
            let line = lines[i].trim();
            if !line.is_empty() {
                parsed.summary = line.to_string();
                i += 1;
                break;
            }
            i += 1;
        }

        // Skip blank line after summary
        if i < lines.len() && lines[i].trim().is_empty() {
            i += 1;
        }

        // Extract description until we hit a section
        let mut desc_lines = Vec::new();
        while i < lines.len() {
            let line = lines[i].trim();
            if Self::is_google_section_header(line) {
                break;
            }
            if !line.is_empty() || !desc_lines.is_empty() {
                desc_lines.push(line);
            }
            i += 1;
        }

        if !desc_lines.is_empty() {
            let desc = desc_lines.join("\n").trim().to_string();
            if !desc.is_empty() {
                parsed.description = Some(desc);
            }
        }

        // Parse sections
        while i < lines.len() {
            let line = lines[i].trim();

            if line.starts_with("Args:")
                || line.starts_with("Arguments:")
                || line.starts_with("Parameters:")
            {
                i += 1;
                i = Self::parse_google_params(&lines, i, &mut parsed.params);
            } else if line.starts_with("Returns:") || line.starts_with("Return:") {
                i += 1;
                i = Self::parse_google_returns(&lines, i, parsed);
            } else if line.starts_with("Raises:") || line.starts_with("Raise:") {
                i += 1;
                i = Self::parse_google_raises(&lines, i, &mut parsed.raises);
            } else if line.starts_with("Examples:") || line.starts_with("Example:") {
                i += 1;
                i = Self::parse_google_examples(&lines, i, &mut parsed.examples);
            } else if Self::is_google_section_header(line) {
                // Generic section (Notes, Warnings, etc.)
                let title = line.trim_end_matches(':').to_string();
                i += 1;
                let (content, next_i) = Self::extract_section_content(&lines, i);
                if !content.is_empty() {
                    parsed.sections.push(SectionDoc::new(title, content));
                }
                i = next_i;
            } else {
                i += 1;
            }
        }
    }

    fn is_google_section_header(line: &str) -> bool {
        line.ends_with(':')
            && (line.starts_with("Args")
                || line.starts_with("Arguments")
                || line.starts_with("Parameters")
                || line.starts_with("Returns")
                || line.starts_with("Return")
                || line.starts_with("Yields")
                || line.starts_with("Yield")
                || line.starts_with("Raises")
                || line.starts_with("Raise")
                || line.starts_with("Examples")
                || line.starts_with("Example")
                || line.starts_with("Note")
                || line.starts_with("Notes")
                || line.starts_with("Warning")
                || line.starts_with("Warnings")
                || line.starts_with("See Also")
                || line.starts_with("Attributes"))
    }

    fn parse_google_params(lines: &[&str], mut i: usize, params: &mut Vec<ParamDoc>) -> usize {
        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            // Stop if we hit another section or end of indentation
            if trimmed.is_empty() {
                i += 1;
                if i < lines.len() && !lines[i].starts_with(' ') && !lines[i].trim().is_empty() {
                    break;
                }
                continue;
            }

            if Self::is_google_section_header(trimmed) {
                break;
            }

            // Check if this is a parameter line (starts with word followed by colon or parenthesis)
            if line.starts_with(' ') {
                if let Some((name, rest)) = Self::parse_google_param_line(trimmed) {
                    let mut description = rest.to_string();

                    // Collect continuation lines
                    i += 1;
                    while i < lines.len() {
                        let next_line = lines[i];
                        let next_trimmed = next_line.trim();

                        // More indented = continuation
                        if next_line.starts_with("        ")
                            || (next_line.starts_with("    ")
                                && !Self::looks_like_param_start(next_trimmed))
                        {
                            if !next_trimmed.is_empty() {
                                description.push(' ');
                                description.push_str(next_trimmed);
                            }
                            i += 1;
                        } else {
                            break;
                        }
                    }

                    let mut param = ParamDoc::new(name, description.trim().to_string());

                    // Check for optional/default markers
                    let desc_lower = param.description.to_lowercase();
                    if desc_lower.contains("optional")
                        || desc_lower.contains("defaults to")
                        || desc_lower.contains("default:")
                    {
                        param.is_optional = true;

                        // Try to extract default value
                        if let Some(default) = Self::extract_default_value(&param.description) {
                            param.default_value = Some(default);
                        }
                    }

                    params.push(param);
                    continue;
                }
            }

            i += 1;
        }
        i
    }

    fn looks_like_param_start(line: &str) -> bool {
        // Simple heuristic: starts with word followed by : or (
        if let Some(first_word_end) = line.find([':', '(']) {
            let word = &line[..first_word_end];
            !word.is_empty() && word.chars().all(|c| c.is_alphanumeric() || c == '_')
        } else {
            false
        }
    }

    fn parse_google_param_line(line: &str) -> Option<(String, &str)> {
        // Format: "name: description" or "name (type): description"
        if let Some(colon_pos) = line.find(':') {
            let before_colon = &line[..colon_pos].trim();
            let after_colon = line[colon_pos + 1..].trim();

            // Extract name (remove type annotation if present)
            let name = if let Some(paren_pos) = before_colon.find('(') {
                before_colon[..paren_pos].trim().to_string()
            } else {
                before_colon.to_string()
            };

            if !name.is_empty() {
                return Some((name, after_colon));
            }
        }
        None
    }

    fn parse_google_returns(lines: &[&str], i: usize, parsed: &mut ParsedDocstring) -> usize {
        let (content, next_i) = Self::extract_section_content(lines, i);
        if !content.is_empty() {
            parsed.returns = Some(ReturnDoc::new(content));
        }
        next_i
    }

    fn parse_google_raises(lines: &[&str], mut i: usize, raises: &mut Vec<RaisesDoc>) -> usize {
        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.is_empty() {
                i += 1;
                continue;
            }

            if Self::is_google_section_header(trimmed) {
                break;
            }

            if line.starts_with(' ') {
                if let Some(colon_pos) = trimmed.find(':') {
                    let exc_type = trimmed[..colon_pos].trim().to_string();
                    let mut description = trimmed[colon_pos + 1..].trim().to_string();

                    // Collect continuation lines
                    i += 1;
                    while i < lines.len() {
                        let next_line = lines[i];
                        if next_line.starts_with("        ") {
                            if !next_line.trim().is_empty() {
                                description.push(' ');
                                description.push_str(next_line.trim());
                            }
                            i += 1;
                        } else {
                            break;
                        }
                    }

                    raises.push(RaisesDoc::new(exc_type, description));
                    continue;
                }
            }

            i += 1;
        }
        i
    }

    fn parse_google_examples(
        lines: &[&str],
        mut i: usize,
        examples: &mut Vec<ExampleDoc>,
    ) -> usize {
        let mut code_lines = Vec::new();
        let mut in_code_block = false;

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if Self::is_google_section_header(trimmed) {
                break;
            }

            // Detect >>> style examples
            if trimmed.starts_with(">>>") {
                if !code_lines.is_empty() {
                    // Save previous example (whether in or out of code block)
                    examples.push(ExampleDoc::new(code_lines.join("\n")));
                    code_lines.clear();
                }
                code_lines.push(trimmed.to_string());
                in_code_block = true;
            } else if in_code_block && trimmed.starts_with("...") {
                code_lines.push(trimmed.to_string());
            } else if in_code_block && !trimmed.is_empty() && !trimmed.starts_with(">>>") {
                // Could be output (numeric result) or next example
                // Check if this line looks like output (starts with digit or is simple value)
                let first_char = trimmed.chars().next().unwrap_or(' ');
                if first_char.is_numeric()
                    || trimmed == "True"
                    || trimmed == "False"
                    || trimmed == "None"
                {
                    // Likely output, include it
                    code_lines.push(trimmed.to_string());
                } else {
                    // New section or description, save current example
                    if !code_lines.is_empty() {
                        examples.push(ExampleDoc::new(code_lines.join("\n")));
                        code_lines.clear();
                    }
                    in_code_block = false;
                }
            } else if trimmed.is_empty() && in_code_block && !code_lines.is_empty() {
                // End of example - blank line
                examples.push(ExampleDoc::new(code_lines.join("\n")));
                code_lines.clear();
                in_code_block = false;
            }

            i += 1;
        }

        // Save any remaining example
        if !code_lines.is_empty() {
            examples.push(ExampleDoc::new(code_lines.join("\n")));
        }

        i
    }

    fn extract_section_content(lines: &[&str], mut i: usize) -> (String, usize) {
        let mut content_lines = Vec::new();

        while i < lines.len() {
            let line = lines[i];
            let trimmed = line.trim();

            if trimmed.is_empty() {
                i += 1;
                continue;
            }

            if Self::is_google_section_header(trimmed) {
                break;
            }

            content_lines.push(trimmed);
            i += 1;
        }

        (content_lines.join(" ").trim().to_string(), i)
    }

    fn extract_default_value(description: &str) -> Option<String> {
        let desc_lower = description.to_lowercase();

        // Look for "defaults to X" or "default: X"
        if let Some(pos) = desc_lower.find("defaults to") {
            let after = &description[pos + 11..].trim();
            if let Some(end) = after.find(['.', ',']) {
                return Some(after[..end].trim().to_string());
            }
            return Some(after.trim().to_string());
        }

        if let Some(pos) = desc_lower.find("default:") {
            let after = &description[pos + 8..].trim();
            if let Some(end) = after.find(['.', ',']) {
                return Some(after[..end].trim().to_string());
            }
            return Some(after.trim().to_string());
        }

        None
    }

    /// Parse NumPy-style docstring
    fn parse_numpy(raw: &str, parsed: &mut ParsedDocstring) {
        let lines: Vec<&str> = raw.lines().collect();
        let mut i = 0;

        // Extract summary
        while i < lines.len() {
            let line = lines[i].trim();
            if !line.is_empty() {
                parsed.summary = line.to_string();
                i += 1;
                break;
            }
            i += 1;
        }

        // Skip blank line and extract description
        if i < lines.len() && lines[i].trim().is_empty() {
            i += 1;
        }

        let mut desc_lines = Vec::new();
        while i < lines.len() {
            let line = lines[i].trim();
            if i + 1 < lines.len() && lines[i + 1].trim().chars().all(|c| c == '-') {
                // Section header coming
                break;
            }
            if !line.is_empty() || !desc_lines.is_empty() {
                desc_lines.push(line);
            }
            i += 1;
        }

        if !desc_lines.is_empty() {
            let desc = desc_lines.join("\n").trim().to_string();
            if !desc.is_empty() {
                parsed.description = Some(desc);
            }
        }

        // Parse sections
        while i < lines.len() {
            if i + 1 < lines.len()
                && lines[i + 1].trim().chars().all(|c| c == '-')
                && lines[i + 1].trim().len() > 2
            {
                let section = lines[i].trim().to_lowercase();
                i += 2; // Skip header and underline

                match section.as_str() {
                    "parameters" | "params" => {
                        i = Self::parse_numpy_params(&lines, i, &mut parsed.params);
                    }
                    "returns" | "return" => {
                        i = Self::parse_numpy_returns(&lines, i, parsed);
                    }
                    "raises" | "raise" => {
                        i = Self::parse_numpy_raises(&lines, i, &mut parsed.raises);
                    }
                    "examples" | "example" => {
                        i = Self::parse_numpy_examples(&lines, i, &mut parsed.examples);
                    }
                    _ => {
                        let title = lines[i - 2].trim().to_string();
                        let (content, next_i) = Self::extract_numpy_section(&lines, i);
                        if !content.is_empty() {
                            parsed.sections.push(SectionDoc::new(title, content));
                        }
                        i = next_i;
                    }
                }
            } else {
                i += 1;
            }
        }
    }

    fn parse_numpy_params(lines: &[&str], mut i: usize, params: &mut Vec<ParamDoc>) -> usize {
        while i < lines.len() {
            let line = lines[i].trim();

            // Check if next section
            if i + 1 < lines.len() && lines[i + 1].trim().chars().all(|c| c == '-') {
                break;
            }

            if line.is_empty() {
                i += 1;
                continue;
            }

            // NumPy format: "name : type" or "name : type, optional"
            if let Some(colon_pos) = line.find(':') {
                let name_part = line[..colon_pos].trim();
                let type_part = line[colon_pos + 1..].trim();

                let mut param = ParamDoc::new(name_part.to_string(), String::new());

                // Parse type
                if let Some(comma_pos) = type_part.find(',') {
                    param.type_hint = Some(type_part[..comma_pos].trim().to_string());
                    let after_comma = type_part[comma_pos + 1..].trim();
                    if after_comma.eq_ignore_ascii_case("optional") {
                        param.is_optional = true;
                    }
                } else {
                    param.type_hint = Some(type_part.to_string());
                }

                // Collect description (indented lines below)
                i += 1;
                let mut desc_lines = Vec::new();
                while i < lines.len() {
                    let next_line = lines[i];
                    if next_line.starts_with("    ") {
                        desc_lines.push(next_line.trim());
                        i += 1;
                    } else if next_line.trim().is_empty() {
                        i += 1;
                    } else {
                        break;
                    }
                }

                param.description = desc_lines.join(" ");
                params.push(param);
                continue;
            }

            i += 1;
        }
        i
    }

    fn parse_numpy_returns(lines: &[&str], mut i: usize, parsed: &mut ParsedDocstring) -> usize {
        let mut type_hint = None;

        // First line might be type
        if i < lines.len() {
            let line = lines[i].trim();
            if !line.is_empty() && !line.starts_with(' ') {
                type_hint = Some(line.to_string());
                i += 1;
            }
        }

        // Collect description
        let mut desc_lines = Vec::new();
        while i < lines.len() {
            let line = lines[i];

            if i + 1 < lines.len() && lines[i + 1].trim().chars().all(|c| c == '-') {
                break;
            }

            if line.starts_with("    ") || line.trim().is_empty() {
                if !line.trim().is_empty() {
                    desc_lines.push(line.trim());
                }
                i += 1;
            } else {
                break;
            }
        }

        let description = desc_lines.join(" ");

        if !description.is_empty() || type_hint.is_some() {
            let mut ret = ReturnDoc::new(description);
            ret.type_hint = type_hint;
            parsed.returns = Some(ret);
        }

        i
    }

    fn parse_numpy_raises(lines: &[&str], mut i: usize, raises: &mut Vec<RaisesDoc>) -> usize {
        while i < lines.len() {
            let line = lines[i].trim();

            if i + 1 < lines.len() && lines[i + 1].trim().chars().all(|c| c == '-') {
                break;
            }

            if line.is_empty() {
                i += 1;
                continue;
            }

            // Exception type on its own line
            if !line.starts_with(' ') && !line.is_empty() {
                let exc_type = line.to_string();

                i += 1;
                let mut desc_lines = Vec::new();
                while i < lines.len() {
                    let next_line = lines[i];
                    if next_line.starts_with("    ") {
                        desc_lines.push(next_line.trim());
                        i += 1;
                    } else if next_line.trim().is_empty() {
                        i += 1;
                    } else {
                        break;
                    }
                }

                raises.push(RaisesDoc::new(exc_type, desc_lines.join(" ")));
                continue;
            }

            i += 1;
        }
        i
    }

    fn parse_numpy_examples(lines: &[&str], mut i: usize, examples: &mut Vec<ExampleDoc>) -> usize {
        let mut code_lines = Vec::new();

        while i < lines.len() {
            let line = lines[i];

            if i + 1 < lines.len() && lines[i + 1].trim().chars().all(|c| c == '-') {
                break;
            }

            let trimmed = line.trim();
            if trimmed.starts_with(">>>") || (!trimmed.is_empty() && !code_lines.is_empty()) {
                code_lines.push(trimmed.to_string());
            } else if trimmed.is_empty() && !code_lines.is_empty() {
                examples.push(ExampleDoc::new(code_lines.join("\n")));
                code_lines.clear();
            }

            i += 1;
        }

        if !code_lines.is_empty() {
            examples.push(ExampleDoc::new(code_lines.join("\n")));
        }

        i
    }

    fn extract_numpy_section(lines: &[&str], mut i: usize) -> (String, usize) {
        let mut content_lines = Vec::new();

        while i < lines.len() {
            if i + 1 < lines.len() && lines[i + 1].trim().chars().all(|c| c == '-') {
                break;
            }

            if !lines[i].trim().is_empty() {
                content_lines.push(lines[i].trim());
            }
            i += 1;
        }

        (content_lines.join(" "), i)
    }

    /// Parse Sphinx-style docstring
    fn parse_sphinx(raw: &str, parsed: &mut ParsedDocstring) {
        let lines: Vec<&str> = raw.lines().collect();
        let mut i = 0;

        // Extract summary (lines before first field)
        let mut summary_lines = Vec::new();
        while i < lines.len() {
            let line = lines[i].trim();
            if line.starts_with(':') {
                break;
            }
            if !line.is_empty() {
                summary_lines.push(line);
            }
            i += 1;
        }

        if !summary_lines.is_empty() {
            parsed.summary = summary_lines[0].to_string();
            if summary_lines.len() > 1 {
                parsed.description = Some(summary_lines[1..].join(" "));
            }
        }

        // Parse fields
        while i < lines.len() {
            let line = lines[i].trim();

            if line.starts_with(":param ") {
                Self::parse_sphinx_param(line, &lines, &mut i, &mut parsed.params);
            } else if line.starts_with(":type ") {
                Self::parse_sphinx_type(line, &mut parsed.params);
                i += 1;
            } else if line.starts_with(":returns:") || line.starts_with(":return:") {
                let desc = line
                    .split_once(':')
                    .and_then(|(_, rest)| rest.split_once(':'))
                    .map(|(_, d)| d.trim().to_string())
                    .unwrap_or_default();
                parsed.returns = Some(ReturnDoc::new(desc));
                i += 1;
            } else if line.starts_with(":rtype:") {
                if let Some(rest) = line.strip_prefix(":rtype:") {
                    if let Some(ref mut ret) = parsed.returns {
                        ret.type_hint = Some(rest.trim().to_string());
                    }
                }
                i += 1;
            } else if line.starts_with(":raises ") || line.starts_with(":raise ") {
                Self::parse_sphinx_raises(line, &mut parsed.raises);
                i += 1;
            } else {
                i += 1;
            }
        }
    }

    fn parse_sphinx_param(line: &str, _lines: &[&str], i: &mut usize, params: &mut Vec<ParamDoc>) {
        // Format: ":param name: description" or ":param type name: description"
        if let Some(rest) = line.strip_prefix(":param ") {
            if let Some(colon_pos) = rest.find(':') {
                let before_colon = &rest[..colon_pos].trim();
                let description = rest[colon_pos + 1..].trim().to_string();

                // Check if there's a type before the name
                let name = if let Some(space_pos) = before_colon.rfind(' ') {
                    before_colon[space_pos + 1..].trim().to_string()
                } else {
                    before_colon.to_string()
                };

                params.push(ParamDoc::new(name, description));
            }
        }
        *i += 1;
    }

    fn parse_sphinx_type(line: &str, params: &mut [ParamDoc]) {
        // Format: ":type name: type"
        if let Some(rest) = line.strip_prefix(":type ") {
            if let Some(colon_pos) = rest.find(':') {
                let name = rest[..colon_pos].trim();
                let type_hint = rest[colon_pos + 1..].trim().to_string();

                // Find matching param and add type
                if let Some(param) = params.iter_mut().find(|p| p.name == name) {
                    param.type_hint = Some(type_hint);
                }
            }
        }
    }

    fn parse_sphinx_raises(line: &str, raises: &mut Vec<RaisesDoc>) {
        // Format: ":raises ExceptionType: description"
        if let Some(rest) = line
            .strip_prefix(":raises ")
            .or_else(|| line.strip_prefix(":raise "))
        {
            if let Some(colon_pos) = rest.find(':') {
                let exc_type = rest[..colon_pos].trim().to_string();
                let description = rest[colon_pos + 1..].trim().to_string();
                raises.push(RaisesDoc::new(exc_type, description));
            }
        }
    }

    /// Parse Epytext-style docstring
    fn parse_epytext(raw: &str, parsed: &mut ParsedDocstring) {
        let lines: Vec<&str> = raw.lines().collect();
        let mut i = 0;

        // Extract summary
        let mut summary_lines = Vec::new();
        while i < lines.len() {
            let line = lines[i].trim();
            if line.starts_with('@') {
                break;
            }
            if !line.is_empty() {
                summary_lines.push(line);
            }
            i += 1;
        }

        if !summary_lines.is_empty() {
            parsed.summary = summary_lines[0].to_string();
            if summary_lines.len() > 1 {
                parsed.description = Some(summary_lines[1..].join(" "));
            }
        }

        // Parse fields
        while i < lines.len() {
            let line = lines[i].trim();

            if line.starts_with("@param ") {
                if let Some(rest) = line.strip_prefix("@param ") {
                    if let Some(colon_pos) = rest.find(':') {
                        let name = rest[..colon_pos].trim().to_string();
                        let description = rest[colon_pos + 1..].trim().to_string();
                        parsed.params.push(ParamDoc::new(name, description));
                    }
                }
            } else if line.starts_with("@return") {
                if let Some(colon_pos) = line.find(':') {
                    let description = line[colon_pos + 1..].trim().to_string();
                    parsed.returns = Some(ReturnDoc::new(description));
                }
            } else if line.starts_with("@raise ") {
                if let Some(rest) = line.strip_prefix("@raise ") {
                    if let Some(colon_pos) = rest.find(':') {
                        let exc_type = rest[..colon_pos].trim().to_string();
                        let description = rest[colon_pos + 1..].trim().to_string();
                        parsed.raises.push(RaisesDoc::new(exc_type, description));
                    }
                }
            }

            i += 1;
        }
    }

    /// Parse fallback for unknown format - extract summary only
    fn parse_fallback(raw: &str, parsed: &mut ParsedDocstring) {
        let lines: Vec<&str> = raw
            .lines()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();

        if !lines.is_empty() {
            parsed.summary = lines[0].to_string();

            if lines.len() > 1 {
                parsed.description = Some(lines[1..].join(" "));
            }
        }
    }
}
