//! Engine adapters for log objects, compaction and compressed queries.
#![deny(private_interfaces)]
pub use log_object::*;
mod catalog;
mod cli;
pub mod compaction;
pub mod ingest_raw;
pub mod object_write;
pub mod profile_store;
mod queries;
mod rag_sql_server;
pub mod rows;
mod search_ext;
mod search_index;
pub mod term_index;
pub use cli::*;
#[cfg(test)]
use queries::*;
pub use rag_sql_server::*;
pub use rows::{
    CompactOpts, CompactReport, IngestOpts, RawWriter, Row, Target, TimeUnit, compact, ingest_rows,
    read_manifest, read_rows, write_manifest,
};
pub use search_ext::*;

#[cfg(test)]
use log_object::access::*;

pub use catalog::ObjMeta as QueryObject;

mod sidecars;
