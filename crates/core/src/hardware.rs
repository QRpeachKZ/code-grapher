/// Hardware detection and profiling for optimal model selection
///
/// Detects system RAM and CPU architecture to select appropriate
/// embedding models and configurations.
use serde::{Deserialize, Serialize};
use std::fmt;

/// Hardware profile categories based on RAM and performance characteristics
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HardwareProfile {
    /// High-performance systems: M4 Pro / M3 Pro / M2 Pro with 16-24GB RAM
    /// Uses larger, more accurate models (Jina v3: 1024 dims, 8K context)
    Pro,

    /// Resource-constrained systems: M1 / M2 / M3 base with 8GB RAM
    /// Uses smaller, faster models (BGE-small: 384 dims, 512 context)
    Air,
}

impl HardwareProfile {
    /// Auto-detect hardware profile based on system RAM
    ///
    /// Threshold: 16GB total RAM
    /// - >= 16GB → Pro profile
    /// - < 16GB → Air profile
    pub fn detect() -> Self {
        match Self::get_total_ram_gb() {
            Ok(ram_gb) if ram_gb >= 16 => {
                tracing::info!("Detected {}GB RAM → Pro profile", ram_gb);
                HardwareProfile::Pro
            }
            Ok(ram_gb) => {
                tracing::info!("Detected {}GB RAM → Air profile", ram_gb);
                HardwareProfile::Air
            }
            Err(e) => {
                tracing::warn!("Failed to detect RAM: {}. Defaulting to Air profile", e);
                HardwareProfile::Air
            }
        }
    }

    /// Get total system RAM in GB
    #[cfg(target_os = "macos")]
    fn get_total_ram_gb() -> Result<u64, String> {
        use std::process::Command;

        let output = Command::new("sysctl")
            .arg("-n")
            .arg("hw.memsize")
            .output()
            .map_err(|e| format!("Failed to run sysctl: {}", e))?;

        let memsize_str = String::from_utf8_lossy(&output.stdout);
        let memsize_bytes: u64 = memsize_str
            .trim()
            .parse()
            .map_err(|e| format!("Failed to parse memsize: {}", e))?;

        // Convert bytes to GB (divide by 1024^3)
        Ok(memsize_bytes / (1024 * 1024 * 1024))
    }

    /// Get total system RAM in GB (Linux)
    #[cfg(target_os = "linux")]
    fn get_total_ram_gb() -> Result<u64, String> {
        use std::fs;

        let meminfo = fs::read_to_string("/proc/meminfo")
            .map_err(|e| format!("Failed to read /proc/meminfo: {}", e))?;

        for line in meminfo.lines() {
            if line.starts_with("MemTotal:") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    let kb: u64 = parts[1]
                        .parse()
                        .map_err(|e| format!("Failed to parse MemTotal: {}", e))?;
                    return Ok(kb / (1024 * 1024)); // KB to GB
                }
            }
        }

        Err("MemTotal not found in /proc/meminfo".to_string())
    }

    /// Get total system RAM in GB (Windows)
    #[cfg(target_os = "windows")]
    fn get_total_ram_gb() -> Result<u64, String> {
        use std::process::Command;

        let output = Command::new("wmic")
            .args(&["ComputerSystem", "get", "TotalPhysicalMemory"])
            .output()
            .map_err(|e| format!("Failed to run wmic: {}", e))?;

        let output_str = String::from_utf8_lossy(&output.stdout);

        // Parse second line (first is header)
        if let Some(line) = output_str.lines().nth(1) {
            let bytes: u64 = line
                .trim()
                .parse()
                .map_err(|e| format!("Failed to parse memory size: {}", e))?;
            return Ok(bytes / (1024 * 1024 * 1024)); // Bytes to GB
        }

        Err("Failed to parse wmic output".to_string())
    }

    /// Get profile name as string
    pub fn as_str(&self) -> &'static str {
        match self {
            HardwareProfile::Pro => "pro",
            HardwareProfile::Air => "air",
        }
    }

    /// Parse profile from string
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "pro" => Some(HardwareProfile::Pro),
            "air" => Some(HardwareProfile::Air),
            "auto" => Some(Self::detect()),
            _ => None,
        }
    }
}

impl fmt::Display for HardwareProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HardwareProfile::Pro => write!(f, "Pro (16-24GB RAM)"),
            HardwareProfile::Air => write!(f, "Air (8GB RAM)"),
        }
    }
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self::detect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ram_detection() {
        // Should not panic
        let _ = HardwareProfile::get_total_ram_gb();
    }

    #[test]
    fn test_profile_detection() {
        // Should return a valid profile
        let profile = HardwareProfile::detect();
        assert!(matches!(
            profile,
            HardwareProfile::Pro | HardwareProfile::Air
        ));
    }

    #[test]
    fn test_profile_parsing() {
        assert_eq!(HardwareProfile::parse("pro"), Some(HardwareProfile::Pro));
        assert_eq!(HardwareProfile::parse("air"), Some(HardwareProfile::Air));
        assert_eq!(HardwareProfile::parse("Pro"), Some(HardwareProfile::Pro));
        assert_eq!(HardwareProfile::parse("AIR"), Some(HardwareProfile::Air));
        assert_eq!(HardwareProfile::parse("invalid"), None);

        // Auto should trigger detection
        assert!(HardwareProfile::parse("auto").is_some());
    }

    #[test]
    fn test_profile_display() {
        assert_eq!(HardwareProfile::Pro.to_string(), "Pro (16-24GB RAM)");
        assert_eq!(HardwareProfile::Air.to_string(), "Air (8GB RAM)");
    }

    #[test]
    fn test_profile_as_str() {
        assert_eq!(HardwareProfile::Pro.as_str(), "pro");
        assert_eq!(HardwareProfile::Air.as_str(), "air");
    }
}
