use anyhow::Result;
use clap::{Parser, Subcommand};
use code_grapher_core::ProjectRegistry;

#[derive(Parser)]
pub struct ProjectsCommand {
    #[command(subcommand)]
    subcommand: ProjectsSubcommand,
}

#[derive(Subcommand)]
enum ProjectsSubcommand {
    /// List all indexed projects
    List,

    /// Show detailed information about a project
    Info {
        /// Project name or ID
        name: String,
    },

    /// Add or update a project alias
    Alias {
        /// Project name or ID
        project: String,

        /// Alias to add
        alias: String,
    },

    /// Set or update project description
    Describe {
        /// Project name or ID
        project: String,

        /// Description text
        description: String,
    },

    /// Remove a project from registry
    Remove {
        /// Project name or ID
        project: String,

        /// Force removal without confirmation
        #[arg(short, long)]
        force: bool,
    },
}

impl ProjectsCommand {
    pub async fn execute(&self) -> Result<()> {
        let registry = ProjectRegistry::load()?;

        match &self.subcommand {
            ProjectsSubcommand::List => self.list_projects(&registry),
            ProjectsSubcommand::Info { name } => self.show_project_info(&registry, name),
            ProjectsSubcommand::Alias { project, alias } => {
                self.add_alias(&registry, project, alias)
            }
            ProjectsSubcommand::Describe {
                project,
                description,
            } => self.set_description(&registry, project, description),
            ProjectsSubcommand::Remove { project, force } => {
                self.remove_project(&registry, project, *force)
            }
        }
    }

    fn list_projects(&self, registry: &ProjectRegistry) -> Result<()> {
        let projects = registry.list_all();

        if projects.is_empty() {
            println!("No projects indexed yet.");
            println!("\nIndex a project using: code-grapher index --project /path/to/project");
            return Ok(());
        }

        println!("📦 Indexed Projects ({} total):\n", projects.len());

        for (i, project) in projects.iter().enumerate() {
            println!("{}. {}", i + 1, project.name);
            println!("   ID: {}", project.id);
            println!("   Path: {}", project.root_path.display());

            if !project.aliases.is_empty() {
                println!("   Aliases: {}", project.aliases.join(", "));
            }

            println!("   Languages: {}", project.languages.join(", "));
            println!(
                "   Nodes: {} | Edges: {}",
                project.node_count, project.edge_count
            );

            if let Some(desc) = &project.description {
                println!("   Description: {}", desc);
            }

            if let Some(accessed) = project.last_accessed {
                println!("   Last accessed: {}", accessed.format("%Y-%m-%d %H:%M:%S"));
            }

            if !project.tags.is_empty() {
                println!("   Tags: {}", project.tags.join(", "));
            }

            println!();
        }

        Ok(())
    }

    fn show_project_info(&self, registry: &ProjectRegistry, name: &str) -> Result<()> {
        // Try exact name match first
        if let Some(project) = registry.find_by_name(name) {
            self.print_project_details(project);
            return Ok(());
        }

        // Try by ID
        if let Some(project) = registry.projects.values().find(|p| p.id == name) {
            self.print_project_details(project);
            return Ok(());
        }

        // Try fuzzy match
        let projects = registry.list_all();
        let matches: Vec<_> = projects
            .iter()
            .filter(|p| {
                p.name.to_lowercase().contains(&name.to_lowercase())
                    || p.aliases
                        .iter()
                        .any(|a| a.to_lowercase().contains(&name.to_lowercase()))
            })
            .collect();

        match matches.len() {
            0 => {
                eprintln!("❌ Project '{}' not found", name);
                eprintln!("\nAvailable projects:");
                for project in projects {
                    eprintln!("  - {} ({})", project.name, project.id);
                }
                anyhow::bail!("Project not found");
            }
            1 => {
                self.print_project_details(matches[0]);
                Ok(())
            }
            _ => {
                eprintln!("❌ Multiple projects match '{}'. Be more specific:", name);
                for project in matches {
                    eprintln!("  - {} ({})", project.name, project.id);
                }
                anyhow::bail!("Ambiguous project name");
            }
        }
    }

    fn print_project_details(&self, project: &code_grapher_core::ProjectInfo) {
        println!("📄 Project Details:\n");
        println!("Name: {}", project.name);
        println!("ID: {}", project.id);
        println!("Path: {}", project.root_path.display());

        if !project.aliases.is_empty() {
            println!("Aliases: {}", project.aliases.join(", "));
        }

        println!("Languages: {}", project.languages.join(", "));
        println!("Nodes indexed: {}", project.node_count);
        println!("Edges in graph: {}", project.edge_count);

        if let Some(desc) = &project.description {
            println!("Description: {}", desc);
        }

        if let Some(accessed) = project.last_accessed {
            println!("Last accessed: {}", accessed.format("%Y-%m-%d %H:%M:%S"));
        }

        if !project.tags.is_empty() {
            println!("Tags: {}", project.tags.join(", "));
        }
    }

    fn add_alias(&self, registry: &ProjectRegistry, project_name: &str, alias: &str) -> Result<()> {
        let mut registry = registry.clone();

        // Find the project
        let project_id = if let Some(project) = registry.find_by_name(project_name) {
            project.id.clone()
        } else if registry.projects.contains_key(project_name) {
            project_name.to_string()
        } else {
            anyhow::bail!("Project '{}' not found", project_name);
        };

        // Add alias to the project
        {
            let project_name_copy = if let Some(project) = registry.projects.get(&project_id) {
                project.name.clone()
            } else {
                return Ok(());
            };

            if let Some(project) = registry.projects.get(&project_id) {
                if project.aliases.contains(&alias.to_string()) {
                    println!(
                        "ℹ️  Alias '{}' already exists for project '{}'",
                        alias, project_name_copy
                    );
                    return Ok(());
                }
            }

            if let Some(project) = registry.projects.get_mut(&project_id) {
                project.aliases.push(alias.to_string());
            }

            registry.rebuild_index();
            registry.save()?;

            println!(
                "✅ Added alias '{}' to project '{}'",
                alias, project_name_copy
            );
        }

        Ok(())
    }

    fn set_description(
        &self,
        registry: &ProjectRegistry,
        project_name: &str,
        description: &str,
    ) -> Result<()> {
        let mut registry = registry.clone();

        // Find the project
        let project_id = if let Some(project) = registry.find_by_name(project_name) {
            project.id.clone()
        } else if registry.projects.contains_key(project_name) {
            project_name.to_string()
        } else {
            anyhow::bail!("Project '{}' not found", project_name);
        };

        // Set description
        let project_name_copy = if let Some(project) = registry.projects.get(&project_id) {
            project.name.clone()
        } else {
            return Ok(());
        };

        if let Some(project) = registry.projects.get_mut(&project_id) {
            project.description = Some(description.to_string());
        }

        registry.save()?;
        println!("✅ Updated description for project '{}'", project_name_copy);

        Ok(())
    }

    fn remove_project(
        &self,
        registry: &ProjectRegistry,
        project_name: &str,
        force: bool,
    ) -> Result<()> {
        let mut registry = registry.clone();

        // Find the project
        let project_id = if let Some(project) = registry.find_by_name(project_name) {
            project.id.clone()
        } else if registry.projects.contains_key(project_name) {
            project_name.to_string()
        } else {
            anyhow::bail!("Project '{}' not found", project_name);
        };

        if let Some(project) = registry.projects.get(&project_id) {
            if !force {
                println!(
                    "⚠️  Are you sure you want to remove project '{}' from the registry?",
                    project.name
                );
                println!("This will NOT delete the project files, only remove it from the index.");
                println!("\nUse --force to skip this confirmation.");
                return Ok(());
            }

            let project_name = project.name.clone();
            registry.projects.remove(&project_id);
            registry.rebuild_index();
            registry.save()?;

            println!("✅ Removed project '{}' from registry", project_name);
        }

        Ok(())
    }
}
