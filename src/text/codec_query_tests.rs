use super::super::catalog::ObjMeta;
use std::collections::BTreeMap;
use std::fs;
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
    fn ordered_word_search_checks_index_hits_and_scans_unknown_sections() {
        use crate::logs::{Direction, LogQuery, LogsStore};
        use crate::storage::{EngineConfig, MemBucket};

        // Digits with an underscore take the term-index path for a case-insensitive word.
        let _blocks = super::super::ingest_raw::test_block_bytes(64);
        let entries = (0..240).map(|i| id_num_row(i, &format!("0_{}", i % 120), i)).collect();
        let mut streams = BTreeMap::from([("T".into(), entries)]);
        let dir = std::env::temp_dir();
        let mut obj = term_index::TEST_FP_BITS.with(|bits| {
            let saved = bits.replace(10);
            let result = encode_spooled_object(spool_rows(&mut streams), Vec::new(), "", true,
                Some((dir.as_path(), None, None, term_index::OFFSETS_K)), RowOrder::Time,
                &FieldHints::default(), 1, &LineOpts::default());
            bits.set(saved);
            result.unwrap().0
        });
        let tail = obj.len() - 12;
        let sections = parse_section_directory(&obj[..tail], obj.len()).unwrap();
        let (i, section) = sections.iter().enumerate().find(|(_, s)| s.kind == term_index::SECTION).unwrap();
        let side = &obj[section.off..section.off + section.len];
        let absent = (0..10_000).map(|i| format!("9_{i}"))
            .find(|word| term_index::word_blocks_in(side, word.as_bytes()).unwrap().unwrap().iter().any(|b| b.rows.is_some()))
            .expect("expected a fingerprint collision with a row-offset posting");

        use store_view::{TermInspection, inspect_term};
        assert!(matches!(inspect_term(&obj, absent.as_bytes()).unwrap(),
            TermInspection::Hit { rows, blocks, .. } if rows > 0 && !blocks.is_empty()));
        assert_eq!(inspect_term(&obj, b"123").unwrap(), TermInspection::IdentifierSkipped);

        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let newest = |tenant, word: &str| {
            let query = LogQuery { line_words: vec![word.to_string()], ..Default::default() };
            let (rows, _) = store.query_ordered(tenant, &query, Direction::Backward, 1, &mut |_, _| true).unwrap();
            rows.first().map(|(_, e)| e.t)
        };
        store.engine().write_object("indexed", "1d", &obj, 0, 239).unwrap();
        assert_eq!(newest("indexed", &absent), None);
        assert_eq!(newest("indexed", "0_3"), Some(123));

        let dir_len = u32::from_le_bytes(obj[tail - 4..tail].try_into().unwrap()) as usize;
        let version = tail - 4 - dir_len + 3 + i * 21 + 2;
        obj[version..version + 2].copy_from_slice(&(term_index::SECTION_VERSION + 1).to_le_bytes());
        assert_eq!(inspect_term(&obj, b"0_3").unwrap(), TermInspection::UnsupportedVersion(term_index::SECTION_VERSION + 1));
        store.engine().write_object("newer", "1d", &obj, 0, 239).unwrap();
        assert_eq!(newest("newer", "0_3"), Some(123));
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
        let (obj, ..) = encode_tslog_object(&mut streams, "", false, RowOrder::Time, 1).unwrap();
        let mut zdec = BlockDecoder::new();
        let tslog = TslogObject::open(&obj, &mut zdec).unwrap();
        assert_eq!(tslog.entries[0].col_ranges["_msg"].mode, COL_ZLINE);
        assert!(tslog.entries.len() >= 2);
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
                let mut scratch = Vec::new();
                let found: u64 = (0..tslog.entries.len()).map(|b| {
                    block_needle_rows(&tslog, b, needle, word_mode, false, &mut zdec, &mut scratch).unwrap().len() as u64
                }).sum();
                assert_eq!(found, want, "needle={needle:?} word={word_mode}");
            }
        }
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

    #[test]
    fn time_range_reads_respect_block_bounds_in_each_row_order() {
        use crate::logs::{LogQuery, LogsStore};
        use crate::storage::{EngineConfig, MemBucket};

        let _block_bytes = super::super::ingest_raw::test_block_bytes(64 << 10);
        let rows = multi_block_rows();
        let mut expected: Vec<_> = rows.iter().filter(|r| (100..=160).contains(&r.ts))
            .map(|r| (r.ts, r.msg.clone())).collect();
        expected.sort();
        for order in [RowOrder::Time, RowOrder::Field("repo".into()), RowOrder::BucketField("repo".into(), 100)] {
            let mut streams = BTreeMap::from([("T".to_string(), rows.clone())]);
            let (obj, _, min_t, max_t, ..) = encode_tslog_object(&mut streams, "", true, order, 1).unwrap();
            let mut zdec = BlockDecoder::new();
            let tslog = TslogObject::open(&obj, &mut zdec).unwrap();
            assert!(tslog.entries.len() > 1);
            for e in &tslog.entries {
                let mut scratch = Vec::new();
                let raw = tslog.read_range(e.ts_range.0, e.ts_range.1, &mut scratch);
                let ts = decode_timestamps(raw, e.count, &mut zdec).unwrap();
                assert_eq!((e.min_t, e.max_t), (*ts.iter().min().unwrap(), *ts.iter().max().unwrap()));
            }

            let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
            store.engine().write_object("t", "1d", &obj, min_t, max_t).unwrap();
            let query = LogQuery { min_t: 100, max_t: 160, ..Default::default() };
            let mut found: Vec<_> = store.query("t", &query).unwrap().into_iter().flat_map(|s| s.entries)
                .map(|e| (e.t, e.line.into_bytes())).collect();
            found.sort();
            assert_eq!(found, expected);
        }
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
        use super::super::columns::{COL_LINE_REF, COL_ZLINE, decode_block_rows};

        let _blocks = super::super::ingest_raw::test_block_bytes(24 << 10);
        let mut rows = spool_rows(&mut line_rows());
        let stored = encode_raw_object(&mut rows, &mut BlockEncoder::new(1), true, true).unwrap().unwrap().data;
        let (lined, ..) = encode_tslog_object(&mut line_rows(), "", true, RowOrder::Time, 1).unwrap();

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
    }

    #[test]
    fn raw_and_compacted_objects_preserve_log_fields() {
        use crate::logs::{LogQuery, LogsStore, NumCmpOp};
        use crate::storage::{EngineConfig, MemBucket};

        let mut first = row(1, "r0");
        first.actor = b"override".to_vec();
        first.msg = br#"{"actor":"writer","n":0.25,"wide":18446744073709551615,"text":""}"#.to_vec();
        let mut second = row(2, "r1");
        second.actor = b"writer".to_vec();
        second.msg = r#"{"actor":"writer","n":10.25,"wide":-9223372036854775807,"text":"Zoë\n日本"}"#.as_bytes().to_vec();
        let mut streams = BTreeMap::from([("T".to_string(), vec![first, second])]);
        let mut rows = spool_rows(&mut streams.clone());
        let raw = encode_raw_object(&mut rows, &mut BlockEncoder::new(1), true, true).unwrap().unwrap().data;
        let (compressed, ..) = encode_tslog_object(&mut streams, "", true, RowOrder::Time, 1).unwrap();

        let store = LogsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        for (tenant, data) in [("raw", raw), ("compressed", compressed)] {
            store.engine().write_object(tenant, "raw", &data, 1, 2).unwrap();
            let streams = store.query(tenant, &LogQuery::default()).unwrap();
            let [stream] = streams.as_slice() else { panic!("expected one stream in {tenant}") };
            let [first, second] = stream.entries.as_slice() else { panic!("expected two rows in {tenant}") };
            assert_eq!(first.fields.get("actor"), Some("override"));
            assert_eq!(first.fields.get("text"), Some(""));
            assert_eq!(first.fields.get("n"), Some("0.25"));
            assert_eq!(first.fields.get("wide"), Some("18446744073709551615"));
            assert_eq!(second.fields.get("wide"), Some("-9223372036854775807"));
            assert_eq!(second.fields.get("text"), Some("Zoë\n日本"));

            let query = LogQuery {
                field_num_cmp: vec![("n".into(), NumCmpOp::Lt, 1.0)],
                project: vec!["repo".into(), "wide".into()],
                ..Default::default()
            };
            let selected = store.query(tenant, &query).unwrap();
            let fields: Vec<_> = selected.iter().flat_map(|s| &s.entries)
                .map(|e| (e.fields.get("repo"), e.fields.get("wide"))).collect();
            assert_eq!(fields, [(Some("r0"), Some("18446744073709551615"))], "{tenant}");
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
            let path = std::env::temp_dir().join(format!("pikatel-ranking-{}-{i}.tslog", std::process::id()));
            fs::write(&path, &data).unwrap();
            ObjMeta { path, key: String::new(), size: data.len() as u64 }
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

    #[test]
    fn offline_ranking_tracks_replaced_objects_and_plain_text() {
        let root = std::env::temp_dir().join(format!("pikatel-search-replace-{}", std::process::id()));
        let put = |messages: &[&str]| {
            let rows = messages.iter().enumerate().map(|(i, msg)| Row {
                ts_ns: i as i64, msg: msg.to_string(), labels: Vec::new(), fields: Vec::new(),
            });
            let obj = ingest_rows("t", rows, &Target::Dir(&root), IngestOpts::default()).unwrap().remove(0);
            ObjMeta { path: root.join(&obj.key), key: obj.key, size: obj.size }
        };
        let original = put(&["connection timeout", "null timeout", r#"{"broken":timeout}"#, r#"{"message":"timeout"}"#]);
        let query = |obj: &ObjMeta, term| run_bm25_query(std::slice::from_ref(obj), term, 10, None, None).unwrap().hits.len();
        let postings = super::super::sidecars::postings_sidecar_path(&original.path);
        fs::write(&postings, b"unbound legacy postings").unwrap();
        assert_eq!(query(&original, "timeout"), 4);
        let replacement = put(&["connection refusal", "null refusal", r#"{"broken":refusal}"#, r#"{"message":"refusal"}"#]);
        assert_eq!(original.path, replacement.path);
        assert_eq!(query(&replacement, "timeout"), 0);
        assert_eq!(query(&replacement, "refusal"), 4);
        fs::remove_dir_all(root).unwrap();
    }
