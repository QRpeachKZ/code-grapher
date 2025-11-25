use async_trait::async_trait;
use code_grapher_core::{CodeNode, NodeId, Result, SearchResult, VectorStore};
use lancedb::{connect, Connection, Table};
use arrow::array::{
    ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, RecordBatchIterator,
    StringArray, StructArray,
};
use arrow::datatypes::{DataType, Field, Schema};
use std::path::Path;
use std::sync::Arc;

pub struct LanceDbVectorStore {
    connection: Connection,
    table_name: String,
}

impl LanceDbVectorStore {
    pub async fn new(db_path: &Path, table_name: &str) -> Result<Self> {
        let connection = connect(db_path.to_str().unwrap())
            .execute()
            .await
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to connect to LanceDB: {}",
                    e
                ))
            })?;

        Ok(Self {
            connection,
            table_name: table_name.to_string(),
        })
    }

    async fn get_or_create_table(&self) -> Result<Table> {
        // Try to open existing table
        match self.connection.open_table(&self.table_name).execute().await {
            Ok(table) => Ok(table),
            Err(_) => {
                // Create new table with schema
                let schema = Self::create_schema();

                // Create an empty batch to initialize the table
                let empty_batch = RecordBatch::new_empty(Arc::new(schema.clone()));
                let batches = RecordBatchIterator::new(
                    vec![Ok(empty_batch)],
                    Arc::new(schema),
                );

                self.connection
                    .create_table(&self.table_name, Box::new(batches))
                    .execute()
                    .await
                    .map_err(|e| {
                        code_grapher_core::CodeGrapherError::StorageError(format!(
                            "Failed to create table: {}",
                            e
                        ))
                    })
            }
        }
    }

    fn create_schema() -> Schema {
        Schema::new(vec![
            Field::new("id", DataType::Utf8, false),
            Field::new("data", DataType::Utf8, false),
            Field::new(
                "embedding",
                DataType::FixedSizeList(
                    Arc::new(Field::new("item", DataType::Float32, true)),
                    384,
                ),
                false,
            ),
        ])
    }

    fn node_to_json(node: &CodeNode) -> Result<String> {
        serde_json::to_string(node).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to serialize node: {}",
                e
            ))
        })
    }

    fn json_to_node(json: &str) -> Result<CodeNode> {
        serde_json::from_str(json).map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to deserialize node: {}",
                e
            ))
        })
    }

    fn create_record_batch(
        nodes: &[CodeNode],
        embeddings: &[Vec<f32>],
    ) -> Result<RecordBatch> {
        let schema = Arc::new(Self::create_schema());

        let ids: Vec<String> = nodes.iter().map(|n| n.id.to_string()).collect();
        let data: Vec<String> = nodes
            .iter()
            .map(|n| Self::node_to_json(n))
            .collect::<Result<Vec<_>>>()?;

        let id_array = StringArray::from(ids);
        let data_array = StringArray::from(data);

        // Create embedding array
        let flat_embeddings: Vec<f32> = embeddings.iter().flatten().copied().collect();
        let embedding_values = Float32Array::from(flat_embeddings);
        let embedding_array = FixedSizeListArray::new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            384,
            Arc::new(embedding_values),
            None,
        );

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(id_array) as ArrayRef,
                Arc::new(data_array) as ArrayRef,
                Arc::new(embedding_array) as ArrayRef,
            ],
        )
        .map_err(|e| {
            code_grapher_core::CodeGrapherError::StorageError(format!(
                "Failed to create record batch: {}",
                e
            ))
        })?;

        Ok(batch)
    }
}

#[async_trait]
impl VectorStore for LanceDbVectorStore {
    async fn upsert(&self, nodes: &[CodeNode], embeddings: &[Vec<f32>]) -> Result<()> {
        if nodes.len() != embeddings.len() {
            return Err(code_grapher_core::CodeGrapherError::StorageError(
                "Nodes and embeddings length mismatch".to_string(),
            ));
        }

        if nodes.is_empty() {
            return Ok(());
        }

        let table = self.get_or_create_table().await?;

        let batch = Self::create_record_batch(nodes, embeddings)?;
        let schema = batch.schema();
        let batches = RecordBatchIterator::new(vec![Ok(batch)], schema);

        table
            .add(Box::new(batches))
            .execute()
            .await
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to add data: {}",
                    e
                ))
            })?;

        Ok(())
    }

    async fn search(&self, query_embedding: &[f32], k: usize) -> Result<Vec<SearchResult>> {
        let table = self.get_or_create_table().await?;

        let results = table
            .vector_search(query_embedding.to_vec())
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to search: {}",
                    e
                ))
            })?
            .limit(k)
            .execute()
            .await
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to execute search: {}",
                    e
                ))
            })?;

        let mut search_results = Vec::new();

        for batch in results {
            let batch = batch.map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to read batch: {}",
                    e
                ))
            })?;

            let data_array = batch
                .column_by_name("data")
                .ok_or_else(|| {
                    code_grapher_core::CodeGrapherError::StorageError(
                        "Missing data column".to_string(),
                    )
                })?
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| {
                    code_grapher_core::CodeGrapherError::StorageError(
                        "Invalid data column type".to_string(),
                    )
                })?;

            // Try to get distance/score column (might be named differently)
            let score_column = batch
                .column_by_name("_distance")
                .or_else(|| batch.column_by_name("score"));

            for i in 0..batch.num_rows() {
                let data_str = data_array.value(i);
                let node = Self::json_to_node(data_str)?;

                // Calculate score from distance if available
                let score = if let Some(score_col) = score_column {
                    if let Some(float_array) = score_col.as_any().downcast_ref::<Float32Array>() {
                        // Convert distance to similarity score (closer = higher score)
                        let distance = float_array.value(i);
                        1.0 / (1.0 + distance)
                    } else {
                        0.5 // Default score
                    }
                } else {
                    0.5
                };

                search_results.push(SearchResult { node, score });
            }
        }

        Ok(search_results)
    }

    async fn delete(&self, ids: &[NodeId]) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }

        let table = self.get_or_create_table().await?;

        for id in ids {
            let predicate = format!("id = '{}'", id);
            table
                .delete(&predicate)
                .await
                .map_err(|e| {
                    code_grapher_core::CodeGrapherError::StorageError(format!(
                        "Failed to delete: {}",
                        e
                    ))
                })?;
        }

        Ok(())
    }

    async fn get(&self, id: NodeId) -> Result<Option<CodeNode>> {
        let table = self.get_or_create_table().await?;

        let query = format!("id = '{}'", id);
        let results = table
            .query()
            .filter(&query)
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to query: {}",
                    e
                ))
            })?
            .execute()
            .await
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to execute query: {}",
                    e
                ))
            })?;

        for batch in results {
            let batch = batch.map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to read batch: {}",
                    e
                ))
            })?;

            if batch.num_rows() > 0 {
                let data_array = batch
                    .column_by_name("data")
                    .ok_or_else(|| {
                        code_grapher_core::CodeGrapherError::StorageError(
                            "Missing data column".to_string(),
                        )
                    })?
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .ok_or_else(|| {
                        code_grapher_core::CodeGrapherError::StorageError(
                            "Invalid data column type".to_string(),
                        )
                    })?;

                let data_str = data_array.value(0);
                let node = Self::json_to_node(data_str)?;
                return Ok(Some(node));
            }
        }

        Ok(None)
    }

    async fn get_all(&self) -> Result<Vec<CodeNode>> {
        let table = self.get_or_create_table().await?;

        let results = table
            .query()
            .execute()
            .await
            .map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to query all: {}",
                    e
                ))
            })?;

        let mut nodes = Vec::new();

        for batch in results {
            let batch = batch.map_err(|e| {
                code_grapher_core::CodeGrapherError::StorageError(format!(
                    "Failed to read batch: {}",
                    e
                ))
            })?;

            let data_array = batch
                .column_by_name("data")
                .ok_or_else(|| {
                    code_grapher_core::CodeGrapherError::StorageError(
                        "Missing data column".to_string(),
                    )
                })?
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| {
                    code_grapher_core::CodeGrapherError::StorageError(
                        "Invalid data column type".to_string(),
                    )
                })?;

            for i in 0..batch.num_rows() {
                let data_str = data_array.value(i);
                let node = Self::json_to_node(data_str)?;
                nodes.push(node);
            }
        }

        Ok(nodes)
    }
}
