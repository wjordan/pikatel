//! Store discovery and CLI around the independent term-index codec.
pub use log_object::term_index::*;
use log_object::platform::{BlockDecoder, cpu_seconds};
use std::{fs, path::{Path, PathBuf}, time::Instant};
use std::sync::atomic::Ordering::Relaxed;
use super::{catalog::load_store_objects, sidecars::SearchObject};

// ---- CLI ---------------------------------------------------------------------------------

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    let pfx = format!("--{}=", name);
    args.iter().find_map(|a| a.strip_prefix(pfx.as_str()))
}

fn sidecar_path(dir: &Path, object: &SearchObject) -> PathBuf {
    dir.join(format!("{}.tix", crate::digest::hex_encode(&object.digest)))
}

// ti-build <store> --out=<dir> [--fp-bits=48] [--threads=8]
fn cli_build(args: &[String]) -> Result<(), String> {
    let out_dir = Path::new(flag(args, "out").ok_or("--out required")?);
    let threads: usize = flag(args, "threads").and_then(|s| s.parse().ok()).unwrap_or(8);
    let fp_bits: u32 = flag(args, "fp-bits").map_or(Ok(DEFAULT_FP_BITS), |s| s.parse().map_err(|_| "bad --fp-bits"))?;
    if !(8..=63).contains(&fp_bits) {
        return Err("--fp-bits must be in 8..=63".into());
    }
    fs::create_dir_all(out_dir).map_err(|e| e.to_string())?;
    for meta in load_store_objects(Path::new(&args[2]), false)? {
        let object = SearchObject::open(&meta.path)?;
        let r = build_mapped(&object.data, &sidecar_path(out_dir, &object), out_dir, threads, fp_bits)?;
        let size = &r.size;
        println!("{}: rows={} blocks={} terms={} pairs={} spool={} max_shard_pairs={} | fp_bits={} total={} ({:.2}% obj) keys={} merged={} pages={} postings={}",
            meta.key, r.rows, r.blocks, r.terms, r.pairs, r.spool_bytes, r.max_shard, fp_bits, size.total,
            size.total as f64 * 100.0 / meta.size as f64, size.keys, size.merged, size.pages_bytes, size.postings_bytes);
        println!("wall tokenize={:.2}s sort={:.2}s build={:.2}s total={:.2}s cpu={:.1}s rss tokenize={:.0}MB peak={:.0}MB",
            r.tokenize_seconds, r.sort_seconds, r.build_seconds, r.tokenize_seconds+r.sort_seconds+r.build_seconds,
            r.cpu_seconds, r.tokenize_rss as f64/1e6, r.peak_rss as f64/1e6);
    }
    Ok(())
}

// ti-count <store> --index=<dir> --term=<word> [--blocks]
fn cli_count(args: &[String]) -> Result<(), String> {
    let (t0, c0) = (Instant::now(), cpu_seconds());
    let dir = Path::new(flag(args, "index").ok_or("--index required")?);
    let term = flag(args, "term").ok_or("--term required")?.as_bytes();
    let want_blocks = args.iter().any(|a| a == "--blocks");
    let (mut total, mut ios, mut bytes, mut merged, mut n_blocks) = (0u64, 0usize, 0usize, false, 0usize);
    let mut zdec = BlockDecoder::new();
    for meta in load_store_objects(Path::new(&args[2]), false)? {
        let object = SearchObject::open(&meta.path)?;
        let src = FileSrc::open(&sidecar_path(dir, &object)).map_err(|e| format!("{e}; rebuild the index for {} with ti-build", meta.key))?;
        let h = read_header(&src)?;
        if let Some(hit) = lookup(&src, &h, term)? {
            total += hit.df;
            merged |= hit.merged;
            n_blocks += hit.n_blocks;
            if want_blocks {
                let (_, counts, _) = load_blocks(&src, &h, &hit, &mut zdec)?;
                if counts.iter().map(|&c| c as u64).sum::<u64>() != hit.df {
                    return Err(format!("rows per block don't sum to df {}", hit.df));
                }
            }
        }
        ios += src.ios.load(Relaxed);
        bytes += src.bytes.load(Relaxed);
    }
    let merged = if merged { " (merged fingerprint)" } else { "" };
    let (kb, ms, cpu) = (bytes as f64 / 1024.0, t0.elapsed().as_secs_f64() * 1000.0, (cpu_seconds() - c0).max(0.0));
    println!("{}: {} rows{} blocks={} io={} app={:.1}KB | median wall={:.3}ms cpu={:.4}s", args[1], total, merged, n_blocks, ios, kb, ms, cpu);
    Ok(())
}

pub(super) fn try_run_cli(args: &[String]) -> Option<Result<(), String>> {
    let cmd = args.get(1)?.as_str();
    if !cmd.starts_with("ti-") {
        return None;
    }
    if args.len() < 3 {
        return Some(Err(format!("usage: {} {} <store> [flags]", args[0], cmd)));
    }
    Some(match cmd {
        "ti-build" => cli_build(args),
        "ti-count" => cli_count(args),
        _ => Err(format!("unknown command {}", cmd)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::{IngestOpts, Row, Target, ingest_rows, write_manifest};

    #[test]
    fn term_counts_distinguish_equal_basenames_across_tenants() {
        let root = std::env::temp_dir().join(format!("pikatel-search-tix-{}", std::process::id()));
        let idx = root.join("index");
        let target = Target::Dir(&root);
        let mut paths = Vec::new();
        for (tenant, message) in [("a", "oranges"), ("b", "bananas")] {
            let row = Row { ts_ns: 1, msg: message.into(), labels: vec![], fields: vec![] };
            let opts = IngestOpts::default();
            let objects = ingest_rows(tenant, [row], &target, opts.clone()).unwrap();
            write_manifest(&target, &format!("logs/{tenant}"), &opts.owner, &objects, opts.unit).unwrap();
            paths.push(root.join(&objects[0].key));
        }
        assert_eq!(paths[0].file_name(), paths[1].file_name());
        let args = ["pikatel".into(), "ti-build".into(), root.display().to_string(), format!("--out={}", idx.display()), "--threads=1".into()];
        cli_build(&args).unwrap();
        let mut counts = Vec::new();
        for path in paths {
            let index = sidecar_path(&idx, &SearchObject::open(&path).unwrap());
            let src = FileSrc::open(&index).unwrap();
            counts.push(lookup(&src, &read_header(&src).unwrap(), b"oranges").unwrap().map_or(0, |hit| hit.df));
        }
        assert_eq!(counts, [1, 0]);
        fs::remove_dir_all(root).unwrap();
    }
}
