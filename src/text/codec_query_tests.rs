use super::super::catalog::ObjMeta;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::sync::atomic::Ordering::Relaxed;
use log_object::{object::TslogObject, lines::LineOpts, object_write::*, spool::*, ingest_raw::*};
use super::super::*;

    /// A GH-shaped row: `actor` and `repo` always, `org` when set.
    #[derive(Clone)]
    struct RawEntry {
        ts: i64,
        msg: Vec<u8>,
        actor: Vec<u8>,
        repo: Vec<u8>,
        org: Vec<u8>,
    }

    fn spool_rows(streams: &mut BTreeMap<String, Vec<RawEntry>>) -> RowSpool {
        let mut rows = RowSpool::new(Spool::memory());
        for (label, entries) in streams.iter_mut() {
            for e in std::mem::take(entries) {
                let fields: [(&str, &[u8]); 3] = [("actor", &e.actor), ("repo", &e.repo), ("org", &e.org)];
                let n = if e.org.is_empty() { 2 } else { 3 };
                rows.push(&[("type", label.as_str())], e.ts, &e.msg, &fields[..n]).unwrap();
            }
        }
        rows
    }

    fn encode_tslog_object(
        streams: &mut BTreeMap<String, Vec<RawEntry>>,
        profile_hash: &str,
        no_text: bool,
        row_order: RowOrder,
        zstd_level: i32,
    ) -> Result<(Vec<u8>, usize, i64, i64, Vec<u8>, Vec<u8>), String> {
        let rows = spool_rows(streams);
        encode_object(rows, &LineOpts::default(), profile_hash, no_text, row_order, zstd_level)
    }

    fn row(ts: i64, repo: &str) -> RawEntry {
        RawEntry {
            ts,
            msg: format!("{{\"repo\":\"{repo}\",\"ts\":{ts}}}").into_bytes(),
            actor: b"a".to_vec(),
            repo: repo.as_bytes().to_vec(),
            org: Vec::new(),
        }
    }


    #[test]
    fn parallel_block_queries_match_serial() {
        let _block_bytes = super::super::ingest_raw::test_block_bytes(64 << 10);
        let pad = "x".repeat(4096);
        let rows: Vec<RawEntry> = (0..70)
            .map(|i| {
                let mut r = row(i, if i % 7 == 0 { "target" } else { "other" });
                r.msg.extend_from_slice(pad.as_bytes());
                r
            })
            .collect();
        let want = rows.iter().filter(|r| r.repo == b"target").count() as u64;
        let want_bytes: u64 =
            rows.iter().filter(|r| r.repo == b"target").map(|r| r.msg.len() as u64).sum();
        let mut streams = BTreeMap::from([("T".to_string(), rows)]);
        let (obj, _, min_t, max_t, bloom, routing) =
            encode_tslog_object(&mut streams, "", true, RowOrder::Time, 1)
                .unwrap();
        let path = std::env::temp_dir().join(format!("tslog-par-{}.tslog", std::process::id()));
        fs::write(&path, &obj).unwrap();
        let objs = [ObjMeta {
            path: path.clone(),
            key: String::new(),
            level: "1d".into(),
            min_t,
            max_t,
            size: obj.len() as u64,
            bloom,
            routing,
        }];
        let blocks = TslogObject::open(&obj, &mut BlockDecoder::new()).unwrap().entries.len();
        assert!(blocks > 1, "needs several blocks, got {blocks}");
        for threads in [1, 4] {
            QUERY_THREADS.store(threads, Relaxed);
            assert_eq!(run_q6_repo_fetch(&objs, b"target").unwrap(), (want, want_bytes));
            assert_eq!(run_q1_term(&objs, "repo", b"target").unwrap(), want);
            assert_eq!(run_q4_q5_scan(&objs, b"target", true, true).unwrap().0, want);
        }
        QUERY_THREADS.store(8, Relaxed);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn shared_objects_prepare_once_and_report_open_errors_to_every_worker() {
        use super::super::{map_slots, SharedObjects};
        use std::sync::atomic::AtomicUsize;
        let meta = |path: std::path::PathBuf| ObjMeta {
            path,
            key: String::new(),
            level: "1d".into(),
            min_t: 0,
            max_t: 0,
            size: 0,
            bloom: Vec::new(),
            routing: Vec::new(),
        };
        let mut streams = BTreeMap::from([("T".to_string(), vec![row(1, "a"), row(2, "b")])]);
        let (obj, ..) =
            encode_tslog_object(&mut streams, "", true, RowOrder::Time, 1)
                .unwrap();
        let path = std::env::temp_dir().join(format!("tslog-shared-{}.tslog", std::process::id()));
        fs::write(&path, &obj).unwrap();
        let objs = [meta(path.clone()), meta(path.with_extension("missing"))];

        let maps = map_slots(&objs);
        let shared = SharedObjects::new(&maps);
        let prepares = AtomicUsize::new(0);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let mut zdec = BlockDecoder::new();
                    let (o, marker) = shared
                        .get(0, &objs[0], &mut zdec, |_, _| {
                            Ok(prepares.fetch_add(1, Relaxed) + 7)
                        })
                        .unwrap();
                    assert_eq!((o.entries.len(), *marker), (1, 7));
                    assert!(shared.get(1, &objs[1], &mut zdec, |_, _| Ok(0)).is_err());
                });
            }
        });
        assert_eq!(prepares.load(Relaxed), 1);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn parallel_aggregates_merge_across_workers() {
        let _block_bytes = super::super::ingest_raw::test_block_bytes(64 << 10);
        let pad = "x".repeat(4096);
        let rows = |n: i64| -> Vec<RawEntry> {
            (0..n)
                .map(|i| {
                    let repo = if i % 7 == 0 { "rare" } else { "common" };
                    let mut r = row(i, repo);
                    r.msg = format!("{{\"lang\":\"{repo}\",\"pad\":\"{pad}\"}}").into_bytes();
                    r
                })
                .collect()
        };
        let mut streams = BTreeMap::from([
            ("WatchEvent".to_string(), rows(70)),
            ("PullRequestEvent".to_string(), rows(70)),
        ]);
        let (obj, _, min_t, max_t, bloom, routing) =
            encode_tslog_object(&mut streams, "", true, RowOrder::Time, 1)
                .unwrap();
        let path = std::env::temp_dir().join(format!("tslog-agg-{}.tslog", std::process::id()));
        fs::write(&path, &obj).unwrap();
        let meta = || ObjMeta {
            path: path.clone(),
            key: String::new(),
            level: "1d".into(),
            min_t,
            max_t,
            size: obj.len() as u64,
            bloom: bloom.clone(),
            routing: routing.clone(),
        };
        let objs = [meta(), meta()];
        let want = |m: u64| vec![("common".to_string(), 60 * m), ("rare".to_string(), 10 * m)];
        for threads in [1, 4] {
            QUERY_THREADS.store(threads, Relaxed);
            assert_eq!(run_q3_watch_repos(&objs[..1]).unwrap(), (70, 1, want(1)));
            assert_eq!(run_q3_watch_repos(&objs).unwrap(), (140, 2, want(2)));
            assert_eq!(run_q7_pr_languages(&objs, "$.lang").unwrap(), (140, 2, want(2)));
        }
        QUERY_THREADS.store(8, Relaxed);
        fs::remove_file(path).unwrap();
    }

    fn id_num_row(ts: i64, id: &str, n: i64) -> RawEntry {
        RawEntry {
            ts,
            msg: format!("{{\"id\":\"{id}\",\"n\":{n}}}").into_bytes(),
            actor: b"a".to_vec(),
            repo: b"r".to_vec(),
            org: Vec::new(),
        }
    }

    #[test]
    fn term_index_counts_and_newest_rows_match_a_scan() {
        use super::super::{run_q4n_newest, term_index};
        let words = ["clickhouse", "kubernetes fix", "the clickhouse", "fix", "ab12cd34ef56ab78cd90"];
        // Small blocks list every hit; large ones hold more than OFFSETS_K of the common words.
        for (block_bytes, n) in [(64, 60usize), (1536, 400)] {
            let _blocks = super::super::ingest_raw::test_block_bytes(block_bytes);
            // Both streams repeat each timestamp, so the newest rows tie across blocks.
            let streams: BTreeMap<String, Vec<RawEntry>> = (0..2usize)
                .map(|k| {
                    let rows = (0..n).map(|i| RawEntry {
                        ts: i as i64 / 3,
                        msg: format!("{{\"id\":\"{}\",\"n\":{}}}", if i % 37 == 5 { "zebra" } else { words[(i + k) % words.len()] }, i + 1000 * k).into_bytes(),
                        actor: b"a".to_vec(),
                        repo: b"r".to_vec(),
                        org: Vec::new(),
                    });
                    (format!("T{k}"), rows.collect())
                })
                .collect();
            let ts_of: HashMap<Vec<u8>, i64> = streams.values().flatten().map(|r| (r.msg.clone(), r.ts)).collect();
            let dir = std::env::temp_dir();
            for k in [None, Some(0), Some(term_index::OFFSETS_K)] {
                let indexed = k.is_some();
                let (obj, ..) = encode_spooled_object(spool_rows(&mut streams.clone()), Vec::new(), "", true,
                    k.map(|k| (dir.as_path(), None, None, k)), RowOrder::Time, &FieldHints::default(), 1, &LineOpts::default()).unwrap();
                let path = dir.join(format!("tslog-terms-{}-{block_bytes}-{k:?}.tslog", std::process::id()));
                fs::write(&path, &obj).unwrap();
                let blocks = TslogObject::open(&obj, &mut BlockDecoder::new()).unwrap().entries.len();
                assert!(blocks > 4, "{blocks} blocks");
                // Readers that skip routing skip the term index too.
                let meta = crate::text::store_view::meta_bounds(&obj, obj.len()).unwrap().unwrap().1;
                let secs = super::super::parse_section_directory(&obj[..obj.len() - 12], obj.len()).unwrap();
                let terms = secs.iter().find(|s| s.kind == term_index::SECTION);
                assert_eq!(indexed, terms.is_some_and(|t| t.off + t.len == meta));
                assert_eq!(indexed, term_index::open_section(&path).unwrap().is_some());
                if k > Some(0) {
                    let listed = |w: &[u8]| term_index::word_blocks(&path, w).unwrap().unwrap().iter().map(|h| h.rows.is_some()).collect::<Vec<_>>();
                    assert!(listed(b"zebra").iter().all(|&l| l));
                    assert_eq!(listed(b"fix").iter().any(|&l| !l), block_bytes > 64);
                }
                let objs = [ObjMeta { path: path.clone(), key: String::new(), level: "1d".into(), min_t: 0, max_t: n as i64 / 3,
                    size: obj.len() as u64, bloom: Vec::new(), routing: Vec::new() }];
                for needle in [&b"clickhouse"[..], b"fix", b"the", b"kubernetes", b"zebra", b"absent", b"ab12cd34ef56ab78cd90", b"1001", b"click-house"] {
                    let mut hits: Vec<i64> = ts_of.iter().filter(|(m, _)| super::super::contains_word_bytes(m, needle)).map(|p| *p.1).collect();
                    hits.sort_unstable_by(|a, b| b.cmp(a));
                    let name = String::from_utf8_lossy(needle);
                    assert_eq!(run_q4_q5_scan(&objs, needle, true, true).unwrap().0, hits.len() as u64, "{name}");
                    let counted = term_index::count_word([path.as_path()], needle).unwrap().map(|c| c.0);
                    let answers = indexed && term_index::answers(needle);
                    assert_eq!(counted, answers.then_some(hits.len() as u64), "{name} indexed={indexed}");
                    for limit in [0, 1, 4, 7, 20] {
                        let (rows, ..) = run_q4n_newest(&objs, needle, limit, false).unwrap();
                        assert_eq!(rows, run_q4n_newest(&objs, needle, limit, true).unwrap().0, "{name} {limit}");
                        let ts: Vec<i64> = rows.iter().map(|r| ts_of[r]).collect();
                        assert_eq!(ts, hits[..limit.min(hits.len())], "{name} {limit}");
                    }
                }
                fs::remove_file(path).unwrap();
            }
        }
    }

    #[test]
    fn q4n_survives_a_colliding_absent_word_and_a_newer_section() {
        use super::super::{contains_word_bytes, run_q4n_newest, term_index};
        let _blocks = super::super::ingest_raw::test_block_bytes(64);
        term_index::TEST_FP_BITS.with(|c| c.set(10));
        let words: Vec<String> = (0..120).map(|i| format!("word{}", "abcdefghij".chars().nth(i % 10).unwrap().to_string().repeat(i / 10 + 1))).collect();
        let mut streams: BTreeMap<String, Vec<RawEntry>> = BTreeMap::new();
        streams.insert("T".into(), (0..240).map(|i| RawEntry {
            ts: i as i64,
            msg: format!("{{\"id\":\"{}\",\"n\":{}}}", words[i % words.len()], i).into_bytes(),
            actor: b"a".to_vec(),
            repo: b"r".to_vec(),
            org: Vec::new(),
        }).collect());
        let dir = std::env::temp_dir();
        let (obj, ..) = encode_spooled_object(spool_rows(&mut streams), Vec::new(), "", true,
            Some((dir.as_path(), None, None, term_index::OFFSETS_K)), RowOrder::Time, &FieldHints::default(), 1, &LineOpts::default()).unwrap();
        term_index::TEST_FP_BITS.with(|c| c.set(term_index::DEFAULT_FP_BITS));
        let path = dir.join(format!("tslog-collide-{}.tslog", std::process::id()));
        fs::write(&path, &obj).unwrap();
        let absent = (0..100_000).map(|i| format!("ghost{}", "klmnopqrst".chars().cycle().skip(i % 10).take(i / 10 % 7 + 1).collect::<String>() + &"u".repeat(i / 70)))
            .find(|w| !streams["T"].iter().any(|r| contains_word_bytes(&r.msg, w.as_bytes()))
                && term_index::word_blocks(&path, w.as_bytes()).unwrap().is_some_and(|b| b.iter().any(|h| h.rows.is_some())))
            .expect("a colliding absent word");
        let objs = [ObjMeta { path: path.clone(), key: String::new(), level: "1d".into(), min_t: 0, max_t: 240,
            size: obj.len() as u64, bloom: Vec::new(), routing: Vec::new() }];
        assert!(run_q4n_newest(&objs, absent.as_bytes(), 5, false).unwrap().0.is_empty(), "{absent}");
        // A section version this reader doesn't know reads as no section: both queries scan.
        let mut newer = obj.clone();
        let tail = newer.len() - 12;
        let dir_len = u32::from_le_bytes(newer[tail - 4..tail].try_into().unwrap()) as usize;
        let d0 = tail - 4 - dir_len;
        let i = (0..(dir_len - 3) / 21).find(|i| newer[d0 + 3 + i * 21..][..2] == term_index::SECTION.to_le_bytes()).unwrap();
        newer[d0 + 3 + i * 21 + 2..][..2].copy_from_slice(&99u16.to_le_bytes());
        fs::write(&path, &newer).unwrap();
        assert!(term_index::open_section(&path).unwrap().is_none());
        assert_eq!(term_index::count_word([path.as_path()], words[3].as_bytes()).unwrap(), None);
        assert_eq!(run_q4n_newest(&objs, words[3].as_bytes(), 1, false).unwrap().0, run_q4n_newest(&objs, words[3].as_bytes(), 1, true).unwrap().0);
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn leaf_search_agrees_with_full_decode() {
        // Repeated hex ids and high-entropy integers exercise compressed value search.
        let mut ids: Vec<String> = vec![
            "4dffe6f2e3796348c27ab12737d9da8a35d08226".into(),
            "3842eff277cecab125243b7ccdc61d2140d4f3bb".into(),
            "5aacd34853a3c9e252f8e3abe844b6721cc47000".into(),
            "fbafe1aa938ccbcd92ab1281122651af1c9888fd".into(),
            "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz".into(),
        ];
        ids.extend((0u64..58).map(|i| format!("{:040x}", i.wrapping_mul(0x9e37_79b9_7f4a_7c15))));
        let mut nums = vec![1396i64, 22677329, -5, 8];
        nums.extend((0u64..37).map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 1) as i64));
        // Scramble repetitions across streams.
        let stream = |k: u64| -> Vec<RawEntry> {
            (0..300u64)
                .map(|i| {
                    let h = ((i + 1) * (k + 1)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 20;
                    let id = &ids[h as usize % ids.len()];
                    id_num_row(i as i64, id, nums[(h >> 8) as usize % nums.len()])
                })
                .collect()
        };
        let mut streams: BTreeMap<String, Vec<RawEntry>> =
            (0..6).map(|k| (format!("T{k}"), stream(k))).collect();
        let msgs: Vec<Vec<u8>> = streams.values().flatten().map(|r| r.msg.clone()).collect();
        let (obj, _, min_t, max_t, bloom, routing) =
            encode_tslog_object(&mut streams, "", false, RowOrder::Time, 1)
                .unwrap();
        let tslog = TslogObject::open(&obj, &mut BlockDecoder::new()).unwrap();
        assert_eq!(tslog.entries[0].col_ranges["_msg"].mode, COL_ZLINE);
        assert!(tslog.entries.len() >= 2);
        let path = std::env::temp_dir().join(format!("tslog-leaf-{}.tslog", std::process::id()));
        fs::write(&path, &obj).unwrap();
        let objs = [ObjMeta {
            path: path.clone(),
            key: String::new(),
            level: "1d".into(),
            min_t,
            max_t,
            size: obj.len() as u64,
            bloom,
            routing,
        }];
        let needles: &[&[u8]] = &[
            b"ab12", b"cd34", b"ab1", b"12ab", b"AB12", b"0000", b"1396", b"22677329", b"139",
            b"-", b"-5", b"8", b":\"4d", b"d\":\"4dff", b"226\",\"n\":1396", b"\",\"n\":", b"\",\"",
            b"n\":-5}", b"d\":\"f", b"{\"id", b"}", b"ab", b"a", b"id", b"n", b"zzzzzzzz", b"clickhouse",
            b"hijklmnopqrstuvw",
        ];
        for &needle in needles {
            for word_mode in [false, true] {
                let want = msgs
                    .iter()
                    .filter(|m| {
                        if word_mode {
                            super::super::contains_word_bytes(m, needle)
                        } else {
                            super::super::contains_subslice(m, needle)
                        }
                    })
                    .count() as u64;
                let name = String::from_utf8_lossy(needle);
                let full = run_q4_q5_scan(&objs, needle, word_mode, false).unwrap().0;
                assert_eq!(full, want, "full {name} word={word_mode}");
                let leaf = run_q4_q5_scan(&objs, needle, word_mode, true).unwrap().0;
                assert_eq!(leaf, want, "leaf {name} word={word_mode}");
            }
        }
        fs::remove_file(path).unwrap();
    }

    fn multi_block_rows() -> Vec<RawEntry> {
        let pad = "x".repeat(4096);
        (0..20)
            .map(|i| {
                let mut r = row(i * 10, ["c", "a", "b"][i as usize % 3]);
                r.msg.extend_from_slice(pad.as_bytes());
                r
            })
            .collect()
    }

    fn encode_multi_block(order: RowOrder) -> (Vec<(i64, i64, Vec<i64>)>, ObjMeta, Vec<u8>) {
        let _block_bytes = super::super::ingest_raw::test_block_bytes(64 << 10);
        let mut streams = BTreeMap::from([("T".to_string(), multi_block_rows())]);
        let (obj, _, min_t, max_t, bloom, routing) =
            encode_tslog_object(&mut streams, "", true, order, 1).unwrap();
        let mut zdec = BlockDecoder::new();
        let tslog = TslogObject::open(&obj, &mut zdec).unwrap();
        let mut scratch = Vec::new();
        let blocks = tslog
            .entries
            .iter()
            .map(|e| {
                let raw = tslog.read_range(e.ts_range.0, e.ts_range.1, &mut scratch);
                (e.min_t, e.max_t, decode_timestamps(raw, e.count, &mut zdec).unwrap())
            })
            .collect();
        let meta = ObjMeta {
            path: std::path::PathBuf::new(),
            key: String::new(),
            level: "1d".into(),
            min_t,
            max_t,
            size: obj.len() as u64,
            bloom,
            routing,
        };
        (blocks, meta, obj)
    }

    fn assert_true_bounds(blocks: &[(i64, i64, Vec<i64>)]) {
        for (min_t, max_t, ts) in blocks {
            assert_eq!((*min_t, *max_t), (*ts.iter().min().unwrap(), *ts.iter().max().unwrap()));
        }
    }

    fn check_time_range(order: RowOrder) {
        let (lo, hi) = (95, 165); // ts 100..=160 of 0, 10, .. 190: 7 rows
        let want_bytes: u64 = multi_block_rows()
            .iter()
            .filter(|r| r.ts >= lo && r.ts < hi)
            .map(|r| r.msg.len() as u64)
            .sum();
        let (blocks, mut meta, obj) = encode_multi_block(order.clone());
        assert_true_bounds(&blocks);
        let path =
            std::env::temp_dir().join(format!("tslog-q8-{}-{:?}.tslog", std::process::id(), order));
        fs::write(&path, &obj).unwrap();
        meta.path = path.clone();
        let objs = [meta];
        let r = run_q8_time_range(&objs, lo, hi, true).unwrap();
        assert_eq!((r.rows, r.bytes), (7, want_bytes), "{order:?}");
        let r = run_q8_time_range(&objs, lo, hi, false).unwrap();
        assert_eq!((r.rows, r.bytes), (7, 0), "{order:?}");
        // Wholly inside: the index alone gives the count, no timestamps read.
        let r = run_q8_time_range(&objs, 0, 1000, false).unwrap();
        assert_eq!((r.rows, r.ts_blocks), (20, 0), "{order:?}");
        // Past the data: nothing touched.
        let r = run_q8_time_range(&objs, 1000, 2000, true).unwrap();
        assert_eq!((r.rows, r.ts_blocks, r.inside_blocks), (0, 0, 0), "{order:?}");
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn time_range_query_on_time_order() {
        check_time_range(RowOrder::Time);
    }

    #[test]
    fn time_range_query_on_repo_order() {
        check_time_range(RowOrder::Field("repo".into()));
    }

    #[test]
    fn time_range_query_on_bucket_repo_order() {
        check_time_range(RowOrder::BucketField("repo".into(), 100));
    }

    /// Rows of several shapes over two streams: fields the line holds at a path, fields it does
    /// not, values that differ on some rows, escapes, absent members and lines that are not JSON.
    fn line_rows() -> BTreeMap<String, Vec<RawEntry>> {
        let langs = ["Rust", "Go", "C", "Zig"];
        let pad = "p".repeat(700);
        (0..2usize)
            .map(|k| {
                let rows = (0..240usize).map(|i| {
                    let repo = if i % 11 == 3 { "caf\u{e9}/\"q\"".to_string() } else { format!("org{}/repo{}", i % 5, i % 13) };
                    let org = if i % 4 == 0 { format!("org{}", i % 5) } else { String::new() };
                    let login = format!("user{}", i % 17);
                    let msg = if i % 50 == 7 {
                        format!("plain line {i} clickhouse {pad}")
                    } else {
                        let quoted = repo.replace('"', "\\\"").replace('\u{e9}', "\\u00e9");
                        let org_part = if org.is_empty() { String::new() } else { format!(",\"org\":{{\"login\":\"{org}\"}}") };
                        let word = if i % 9 == 2 { "clickhouse" } else { "fix" };
                        format!(
                            "{{\"id\":\"{i}\",\"actor\":{{\"login\":\"{login}\"}},\"repo\":{{\"name\":\"{quoted}\"}}{org_part},\"payload\":{{\"pull_request\":{{\"base\":{{\"repo\":{{\"language\":\"{}\"}}}}}},\"note\":\"{word} {pad}\"}},\"n\":{}}}",
                            langs[i % 4],
                            i + 1000 * k
                        )
                    };
                    RawEntry {
                        ts: i as i64 / 3,
                        msg: msg.into_bytes(),
                        // The second stream's actors are nowhere in its lines.
                        actor: if k == 1 { format!("zz{i}") } else if i % 9 == 4 { "someone-else".into() } else { login }.into_bytes(),
                        repo: repo.into_bytes(),
                        org: org.into_bytes(),
                    }
                });
                (format!("T{k}"), rows.collect())
            })
            .collect()
    }

    #[test]
    fn lines_in_zform_answer_as_stored_columns_do() {
        use super::super::{columns::{COL_LINE_REF, COL_ZLINE, decode_block_rows}, lines::LineOpts, run_q4n_newest, term_index};
        let _blocks = super::super::ingest_raw::test_block_bytes(24 << 10);
        let dir = std::env::temp_dir();
        let encode = |raw: bool, name: &str| {
            let mut rows = spool_rows(&mut line_rows());
            let obj = if raw {
                encode_raw_object(&mut rows, &mut BlockEncoder::new(1), true, true).unwrap().unwrap().data
            } else {
                encode_spooled_object(rows, Vec::new(), "", true,
                    Some((dir.as_path(), None, None, term_index::OFFSETS_K)), RowOrder::Time, &FieldHints::default(), 1, &LineOpts::default()).unwrap().0
            };
            let path = dir.join(format!("tslog-lines-{}-{name}.tslog", std::process::id()));
            fs::write(&path, &obj).unwrap();
            let meta = ObjMeta { path, key: String::new(), level: "1d".into(), min_t: 0, max_t: 80, size: obj.len() as u64, bloom: Vec::new(), routing: Vec::new() };
            (obj, [meta])
        };
        let (stored, stored_objs) = encode(true, "raw");
        let (lined, lined_objs) = encode(false, "zform");

        let mut zdec = BlockDecoder::new();
        let mut a = TslogObject::open(&stored, &mut zdec).unwrap();
        let mut b = TslogObject::open(&lined, &mut zdec).unwrap();
        assert!(a.entries.len() > 8 && a.entries.len() == b.entries.len());
        assert!(b.lines.as_ref().unwrap().file.blocks().count() > 2);
        let mode = |blk: usize, col: &str| b.entries[blk].col_ranges[col].mode;
        let (t0, t1) = (0, b.entries.len() - 1);
        assert!([t0, t1].iter().all(|&blk| mode(blk, "_msg") == COL_ZLINE && mode(blk, "repo") == COL_LINE_REF));
        assert!(mode(t0, "actor") == COL_LINE_REF && mode(t1, "actor") != COL_LINE_REF);
        for blk in 0..a.entries.len() {
            let sel: Vec<usize> = (0..a.entries[blk].count).filter(|r| r % 3 == 1).collect();
            for sel in [None, Some(sel.as_slice())] {
                assert_eq!(
                    decode_block_rows(&mut a, blk, sel, None, &mut zdec).unwrap(),
                    decode_block_rows(&mut b, blk, sel, None, &mut zdec).unwrap(),
                    "block {blk}"
                );
            }
        }

        let both = |name: &str, q: &dyn Fn(&[ObjMeta]) -> String| assert_eq!(q(&stored_objs), q(&lined_objs), "{name}");
        for threads in [1, 4] {
            QUERY_THREADS.store(threads, Relaxed);
            for repo in [&b"org1/repo1"[..], "caf\u{e9}/\"q\"".as_bytes(), b"absent"] {
                both("q6", &|o| format!("{:?}", run_q6_repo_fetch(o, repo).unwrap()));
                both("q1", &|o| format!("{:?}", run_q1_term(o, "repo", repo).unwrap()));
            }
            both("q1 actor", &|o| format!("{:?}", run_q1_term(o, "actor", b"someone-else").unwrap()));
            for needle in [&b"clickhouse"[..], b"fix", b"plain", b"user3", b"absent", b"1017"] {
                for (word, leaf) in [(true, true), (false, true), (false, false)] {
                    both("q4/q5", &|o| format!("{:?}", run_q4_q5_scan(o, needle, word, leaf).unwrap().0));
                }
                for limit in [1, 7, 20] {
                    for brute in [false, true] {
                        both("q4n", &|o| format!("{:?}", run_q4n_newest(o, needle, limit, brute).unwrap().0));
                    }
                }
            }
            both("q7", &|o| format!("{:?}", run_q7_pr_languages(o, "$.payload.pull_request.base.repo.language").unwrap()));
            both("q8", &|o| {
                let r = run_q8_time_range(o, 10, 40, true).unwrap();
                format!("{:?}", (r.rows, r.bytes))
            });
            both("hourly bytes", &|o| format!("{:?}", run_q1_hourly_bytes(o).unwrap()));
            both("full decode", &|o| format!("{:?}", run_full_decode(o).unwrap()));
        }
        QUERY_THREADS.store(8, Relaxed);
        for o in [stored_objs, lined_objs] {
            fs::remove_file(&o[0].path).unwrap();
        }
    }

    #[test]
    fn sql_filters_and_projections_agree_before_and_after_compaction() {
        let _blocks = super::super::ingest_raw::test_block_bytes(1024);
        let mut streams = BTreeMap::from([("T".to_string(), (0..24).map(|i| {
            let mut entry = row(i, if i % 2 == 0 { "r0" } else { "r1" });
            entry.actor = if i % 5 == 0 { b"override".to_vec() } else { b"writer".to_vec() };
            let note = if i % 2 == 0 { "needle" } else { "needles" };
            let text = if i % 6 == 0 { "" } else { "Zoë\\n日本" };
            entry.msg = if i == 23 {
                b"plain needle".to_vec()
            } else {
                format!(r#"{{"repo":{{"name":"r{}"}},"actor":{{"login":"writer"}},"note":"{note}","n":{i}.25,"wide":18446744073709551615,"text":"{text}"}}"#, i % 2).into_bytes()
            };
            entry
        }).collect())]);
        let mut rows = spool_rows(&mut streams.clone());
        let raw = encode_raw_object(&mut rows, &mut BlockEncoder::new(1), true, true).unwrap().unwrap().data;
        let (compressed, ..) = encode_tslog_object(&mut streams, "", true, RowOrder::Time, 1).unwrap();
        let paths = ["raw", "compressed"].map(|kind| std::env::temp_dir().join(format!("tsdb-sql-codec-{}-{kind}.tslog", std::process::id())));
        for (path, bytes) in paths.iter().zip([raw, compressed]) {
            fs::write(path, bytes).unwrap();
        }
        let compare = |sql: &str| {
            let a = run_sql_query(&paths[0], sql, false).unwrap();
            let b = run_sql_query(&paths[1], sql, false).unwrap();
            assert_eq!(a.columns, b.columns, "{sql}");
            assert_eq!(a.matched_rows, b.matched_rows, "{sql}");
            assert_eq!(a.rows, b.rows, "{sql}");
            b
        };
        for (predicate, count) in [
            ("WORD('needle')", 13),
            ("CONTAINS('needle')", 24),
            ("NOT WORD('needle')", 11),
            ("WORD('absent') OR actor = 'override'", 5),
            ("WORD('needle') AND $.n >= 10.25", 7),
            ("$.n < 3.5", 4),
            ("$.text = ''", 4),
            ("$.note LIKE 'needl%'", 23),
            ("repo IN ('r0', 'r1')", 24),
        ] {
            let sql = format!("SELECT COUNT(*) FROM logs WHERE {predicate}");
            assert_eq!(compare(&sql).matched_rows, count, "{sql}");
        }
        let projected = compare("SELECT $.n, $.wide, $.text, actor FROM logs WHERE $.n < 1 LIMIT 10");
        assert_eq!(projected.rows, vec![vec!["0.25", "18446744073709551615", "", "override"]]);
        compare("SELECT $.text, COUNT(*) FROM logs GROUP BY $.text LIMIT 10");
        compare("SELECT repo, actor, $.note, $.text FROM logs WHERE WORD('needle') LIMIT 5");
        for path in paths {
            fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn vocabulary_ranking_is_independent_of_message_encoding() {
        let _blocks = super::super::ingest_raw::test_block_bytes(512);
        let rows: Vec<_> = (0..24).map(|i| {
            let mut r = row(i, if i % 2 == 0 { "selected" } else { "other" });
            let body = if i % 3 == 0 { "fix memory leak in query engine" } else { "improve database query performance today" };
            r.msg = format!(r#"{{"title":"database change","body":"{body}","n":{i}}}"#).into_bytes(); r
        }).collect();
        let mut streams = BTreeMap::from([("T".into(), rows)]);
        let mut raw_rows = spool_rows(&mut streams.clone());
        let raw = encode_raw_object(&mut raw_rows, &mut BlockEncoder::new(1), true, true).unwrap().unwrap().data;
        let (compressed, ..) = encode_tslog_object(&mut streams, "", true, RowOrder::Time, 1).unwrap();
        let objects: Vec<_> = [raw, compressed].into_iter().enumerate().map(|(i, data)| {
            let path = std::env::temp_dir().join(format!("tsdb-ranking-{}-{i}.tslog", std::process::id()));
            fs::write(&path, &data).unwrap();
            ObjMeta { path, key: String::new(), level: "1d".into(), min_t: 0, max_t: 24, size: data.len() as u64, bloom: Vec::new(), routing: Vec::new() }
        }).collect();
        let answers = |object: &ObjMeta| {
            let objs = std::slice::from_ref(object);
            let lexical = run_bm25_query(objs, "memory leak", 5, Some("T"), Some("selected")).unwrap();
            let vector = run_vector_search(objs, "fix memory leak in query engine", 5, 64, Some("T"), Some("selected")).unwrap();
            assert!(!lexical.hits.is_empty() && !vector.hits.is_empty());
            assert!(lexical.hits.iter().chain(&vector.hits).all(|h| h.repo == "selected"));
            let rows = |hits: Vec<SearchHit>| hits.into_iter().map(|h| (h.block_idx, h.row_idx, h.score.to_bits())).collect::<Vec<_>>();
            (rows(lexical.hits), rows(vector.hits))
        };
        let expected = answers(&objects[0]);
        assert_eq!(expected, answers(&objects[1]));
        assert_eq!(expected, answers(&objects[1]));
        for obj in objects {
            fs::remove_file(super::super::sidecars::postings_sidecar_path(&obj.path)).unwrap();
            fs::remove_file(obj.path).unwrap();
        }
    }
