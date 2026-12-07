use std::sync::Arc;

use resource_budget::cache::ObjectCache;

use crate::{
    ProjText,
    format::{SEC_ZINDEX, SEC_ZLINES, parse_section_directory},
    ingest_raw::test_block_bytes,
    lines::LineOpts,
    object_write::{FieldHints, RowOrder, encode_spooled_object},
    spool::{RowSpool, Spool},
    store_view::{LineFile, NativeView, open_plan},
};

fn object() -> Vec<u8> {
    let _limit = test_block_bytes(8 << 10);
    let mut rows = RowSpool::new(Spool::memory());
    let mut state = 37u64;
    for i in 0..96 {
        let body: String = (0..512)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (b'a' + (state % 26) as u8) as char
            })
            .collect();
        let value = format!("user{}", i % 7);
        let message = format!(r#"{{"id":{i},"actor":{{"name":"{value}"}},"body":"{body}"}}"#);
        rows.push(
            &[("service", "api")],
            i,
            message.as_bytes(),
            &[("actor", value.as_bytes())],
        )
        .unwrap();
    }
    encode(rows)
}

fn encode(rows: RowSpool) -> Vec<u8> {
    encode_with(rows, &LineOpts::default())
}

fn encode_with(rows: RowSpool, lines: &LineOpts) -> Vec<u8> {
    encode_spooled_object(
        rows,
        Vec::new(),
        "",
        true,
        None,
        RowOrder::Time,
        &FieldHints::default(),
        1,
        lines,
    )
    .unwrap()
    .0
}

#[test]
fn ranked_objects_keep_postings_lazy_and_split_only_the_text() {
    use crate::object_write::{ObjectIndexes, RankedRows, encode_spooled_object_with_indexes};
    let mut rows = RowSpool::new(Spool::memory());
    let text = "a study of text ".repeat(400);
    for i in 0..8 {
        rows.push(&[("service", "logs")], i, text.as_bytes(), &[]).unwrap();
    }
    let budget = resource_budget::Budget::new(8 << 20);
    let indexes = ObjectIndexes { terms: None, vectors: None, ranked: Some(RankedRows {
        budget: &budget, tenant: "t", fields: &[], add: |builder, _, _, rows, i| builder.push_projected(rows.msg(i), &Default::default(), || unreachable!()),
    }) };
    let mut data = encode_spooled_object_with_indexes(rows, Vec::new(), "", true, indexes,
        RowOrder::Time, &FieldHints::default(), 1, &LineOpts::default()).unwrap().0;
    let obj = crate::TslogObject::open(&data, &mut crate::BlockDecoder::new()).unwrap();
    assert_eq!(obj.entries.len(), 1);
    assert!(obj.lines.as_ref().unwrap().zblocks() > 1);
    let plan = open_plan(&data, data.len()).unwrap().unwrap();
    let (off, len) = open(&data, &ObjectCache::new(1 << 20)).ranked_section().unwrap().unwrap();
    assert!(crate::store_view::inspect(&data).unwrap().sections.contains(&("ranked postings", len)));
    assert!(off + len <= plan.tail_off);
    assert!(plan.ranges.iter().all(|&(start, n)| start >= off + len || start + n <= off));
    assert_eq!(budget.used(), 0);

    let sections = parse_section_directory(&data[..data.len() - 12], data.len()).unwrap();
    let at = sections.iter().find(|s| s.kind == crate::format::SEC_RANKED).unwrap().off;
    data[at..at + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(NativeView::whole(data).unwrap().ranked_section().is_err());
}

fn open(data: &[u8], cache: &Arc<ObjectCache>) -> NativeView {
    let plan = open_plan(data, data.len()).unwrap().unwrap();
    let sections = parse_section_directory(&data[..data.len() - 12], data.len()).unwrap();
    for section in sections
        .iter()
        .filter(|s| matches!(s.kind, SEC_ZLINES | SEC_ZINDEX))
    {
        assert!(section.off + section.len <= plan.tail_off);
        assert!(
            plan.ranges
                .iter()
                .all(|&(off, len)| off + len <= section.off || off >= section.off + section.len)
        );
    }
    let pieces: Vec<_> = plan
        .ranges
        .iter()
        .map(|&(off, len)| &data[off..off + len])
        .collect();
    let planned = |lines: Option<&LineFile>| {
        let cache = cache.clone();
        let cached = Box::new(move |off, len| cache.get(&format!("object@{off}:{len}")).map(Into::into));
        NativeView::open_planned(data.len(), &plan, &data[plan.tail_off..], &pieces, cached, lines).unwrap()
    };
    // Every test reads through a view that took its zform file from an earlier open.
    let kept = planned(None).line_file().expect("a zform file");
    let mut view = planned(Some(&kept));
    for b in 0..view.blocks.len() {
        let block = &view.blocks[b];
        view.fill(b, &data[block.off..block.off + block.len])
            .unwrap();
    }
    view
}

fn drive<T>(
    data: &[u8],
    cache: &ObjectCache,
    view: &NativeView,
    mut op: impl FnMut() -> Result<T, String>,
) -> (T, usize, usize) {
    let (mut rounds, mut bytes) = (0, 0);
    loop {
        let result = op();
        let missing = view.take_missing();
        if missing.is_empty() {
            return (result.unwrap(), rounds, bytes);
        }
        rounds += 1;
        assert!(rounds <= 8, "range fetching made no progress: {missing:?}");
        for (off, len) in missing {
            let (off, len) = (off as usize, len as usize);
            let key = format!("object@{off}:{len}");
            assert!(cache.get(&key).is_none(), "fetched the same range twice");
            let (part, _) = cache
                .load_sized(&key, len as u64, || Ok(data[off..off + len].to_vec()))
                .unwrap();
            bytes += len;
            view.put(off as u64, part.into()).unwrap();
        }
    }
}

#[test]
fn zform_projection_reads_only_needed_parts_and_reuses_cached_ranges() {
    let data = object();
    let cache = ObjectCache::new(8 << 20);
    let view = open(&data, &cache);
    assert!(view.blocks.len() > 2);
    let (projection, rounds, bytes) = drive(&data, &cache, &view, || {
        view.project(0, &[], &["actor.name", "id"])
    });
    let projection = projection.unwrap();
    assert_eq!(projection.ts.len(), view.blocks[0].rows);
    for (i, values) in projection.derived[0].iter().enumerate() {
        assert_eq!(
            values,
            &(ProjText::Json, format!("\"user{}\"", i % 7).into_bytes())
        );
        assert_eq!(
            projection.derived[1][i],
            (ProjText::Json, i.to_string().into_bytes())
        );
    }
    assert!(rounds <= 3, "projection took {rounds} fetch rounds");
    assert!(
        bytes < data.len() / 3,
        "projection fetched {bytes} of {} bytes",
        data.len()
    );
    let warm = open(&data, &cache);
    let (again, rounds, bytes) = drive(&data, &cache, &warm, || {
        warm.project(0, &[], &["actor.name", "id"])
    });
    assert_eq!(again.unwrap().derived, projection.derived);
    assert_eq!((rounds, bytes), (0, 0));
}

#[test]
fn a_text_search_reads_the_identifier_filter_only_for_indexed_needles() {
    let data = object();
    let sections = parse_section_directory(&data[..data.len() - 12], data.len()).unwrap();
    let ids = sections.iter().find(|s| s.kind == super::ident_index::SECTION).unwrap();
    let key = format!("object@{}:{}", ids.off, ids.len);
    let cache = ObjectCache::new(8 << 20);
    let view = open(&data, &cache);
    let all = vec![true; view.blocks.len()];
    let _ = drive(&data, &cache, &view, || view.may_contain_all(&all, &[b"user3", b"id"], false));
    assert!(cache.get(&key).is_none());
    let _ = drive(&data, &cache, &view, || view.may_contain_all(&all, &[b"user3", b"deadbeef"], false));
    assert!(cache.get(&key).is_some());
}

#[test]
fn zform_server_filters_batch_ranges_without_replaying_rows() {
    let data = object();
    let cache = ObjectCache::new(8 << 20);
    let view = open(&data, &cache);
    let blocks: Vec<_> = (0..view.blocks.len()).collect();
    let mut done = 0;
    let mut actual = Vec::new();
    let (_, rounds, _) = drive(&data, &cache, &view, || {
        view.decode_where(
            &blocks[done..],
            &[],
            &[],
            &[(b"user3", false, false)],
            (i64::MIN, i64::MAX),
            None,
            None,
            |_, rows, _| {
                done += 1;
                actual.extend(rows.0.into_iter().zip(rows.1));
                true
            },
        )
    });
    assert!(
        rounds <= 4,
        "{} blocks required {rounds} rounds",
        blocks.len()
    );
    assert_eq!(
        actual.iter().map(|r| r.0).collect::<Vec<_>>(),
        (0..96).filter(|i| i % 7 == 3).collect::<Vec<_>>()
    );
    assert!(
        actual
            .iter()
            .all(|(_, line)| line.windows(5).any(|w| w == b"user3"))
    );
    let whole = NativeView::whole(data).unwrap();
    let mut expected = Vec::new();
    whole
        .decode_where(
            &blocks,
            &[],
            &[],
            &[(b"user3", false, false)],
            (i64::MIN, i64::MAX),
            None,
            None,
            |_, rows, _| {
                expected.extend(rows.0.into_iter().zip(rows.1));
                true
            },
        )
        .unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn zform_projection_keeps_database_field_semantics() {
    for (message, projectable) in [
        (
            br#"{"id":7,"actor":{"name":"a\"b"},"empty":"","nil":null}"#.as_slice(),
            true,
        ),
        (b"id=7 actor.name=user3", false),
        (b"  {\"id\":7}  ", false),
        (
            br#"{"actor.name":"literal","actor":{"name":"nested"}}"#,
            false,
        ),
    ] {
        let mut rows = RowSpool::new(Spool::memory());
        for i in 0..8 {
            rows.push::<&str, &str>(&[], i, message, &[]).unwrap();
        }
        let data = encode(rows);
        let cache = ObjectCache::new(1 << 20);
        let view = open(&data, &cache);
        assert!(view.project(0, &[], &["actor[]"]).unwrap().is_none());
        let (projected, _, _) = drive(&data, &cache, &view, || {
            view.project(0, &[], &["actor.name", "empty", "nil", "missing"])
        });
        assert_eq!(
            projected.is_some(),
            projectable,
            "{}",
            String::from_utf8_lossy(message)
        );
        if let Some(p) = projected {
            for row in 0..8 {
                assert_eq!(p.derived[0][row], (ProjText::Json, br#""a\"b""#.to_vec()));
                assert_eq!(p.derived[1][row], (ProjText::Json, b"\"\"".to_vec()));
                assert_eq!(p.derived[2][row], (ProjText::Json, b"null".to_vec()));
                assert_eq!(p.derived[3][row], (ProjText::Absent, Vec::new()));
            }
        }
    }
}

#[test]
fn aggregate_visitors_resume_after_cached_prefix_and_batch_remaining_ranges() {
    let data = object();
    for projection in [false, true] {
        let cache = ObjectCache::new(8 << 20);
        let view = open(&data, &cache);
        let blocks: Vec<_> = (0..view.blocks.len()).collect();
        let visit = |blocks: &[usize], out: &mut Vec<(i64, Vec<u8>)>| {
            if projection {
                view.project_each(blocks, &[], &["actor.name"], |_, p| {
                    let p = p.unwrap();
                    out.extend(p.ts.into_iter().zip(p.derived[0].iter().map(|v| v.1.clone())));
                    true
                })
            } else {
                view.visit_field(blocks, "actor", &[], &[], (0, 95), |_, t, v| {
                    out.push((t, v.to_vec()));
                    true
                }).map(|(fallback, more, done)| {
                    assert!(fallback.is_empty());
                    (more, done)
                })
            }
        };
        // A retry must keep progress made before a later block reports missing bytes.
        let (_, warm_rounds, _) = drive(&data, &cache, &view, || visit(&[0], &mut Vec::new()));
        assert!(warm_rounds > 0);
        let (mut done, mut out, mut first_prefix) = (0, Vec::new(), None);
        let (_, rounds, bytes) = drive(&data, &cache, &view, || {
            let (more, consumed) = visit(&blocks[done..], &mut out)?;
            assert!(more);
            first_prefix.get_or_insert(consumed);
            done += consumed;
            Ok(())
        });
        assert!(first_prefix.unwrap() > 0 && first_prefix.unwrap() < blocks.len());
        assert_eq!(done, blocks.len());
        assert!(rounds <= 3, "{rounds} rounds for {} blocks", blocks.len());
        assert!(bytes < data.len() / 2, "read {bytes} of {} bytes", data.len());
        let expected: Vec<_> = (0..96).map(|i| {
            let v = if projection { format!("\"user{}\"", i % 7) } else { format!("user{}", i % 7) };
            (i, v.into_bytes())
        }).collect();
        assert_eq!(out, expected);

        let mut calls = 0;
        let (_, rounds, _) = drive(&data, &cache, &view, || {
            view.project_each(&blocks, &[], &["actor.name"], |_, _| { calls += 1; false })
        });
        assert_eq!((calls, rounds), (1, 0));
    }
}

#[test]
fn profiled_object_stores_shared_values_once_and_keeps_its_dictionary_between_opens() {
    let _limit = test_block_bytes(8 << 10);
    let mut state = 91u64;
    let notes: Vec<String> = (0..6)
        .map(|_| {
            (0..400)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (b'a' + (state % 26) as u8) as char
                })
                .collect()
        })
        .collect();
    let messages: Vec<String> = (0..120)
        .map(|i| format!(r#"{{"id":{i},"note":"{}"}}"#, notes[i % 6]))
        .collect();
    let mut sample = Vec::new();
    for m in &messages {
        sample.extend_from_slice(&(m.len() as u32).to_le_bytes());
        sample.extend_from_slice(m.as_bytes());
    }
    let train = zform::TrainOptions { framing: zform::FramingSpec::LengthU32Le, ..Default::default() };
    let profile = zform::train(sample.as_slice(), &train, None).unwrap().bytes;
    let object = |lines: &LineOpts| {
        let mut rows = RowSpool::new(Spool::memory());
        for (i, m) in messages.iter().enumerate() {
            rows.push::<&str, &str>(&[], i as i64, m.as_bytes(), &[]).unwrap();
        }
        encode_with(rows, lines)
    };
    let data = object(&LineOpts { profile: Some(profile.clone()), ..LineOpts::default() });
    // Without a profile there is no dictionary, and every block spells the notes out.
    let plain = object(&LineOpts::default());
    assert!(data.len() * 5 < plain.len() * 4, "{} {}", data.len(), plain.len());
    // A draft keeps the profile and goes without the dictionary.
    let draft = object(&LineOpts { profile: Some(profile), draft: true });
    assert!(data.len() * 5 < draft.len() * 4, "{} {}", data.len(), draft.len());
    let mut zdec = crate::BlockDecoder::new();
    let lines = crate::object::TslogObject::open(&draft, &mut zdec).unwrap().lines.unwrap();
    assert!(lines.file.dictionary_id().is_none());
    assert_eq!(lines.records(&lines.rows(0, None)).unwrap()[0], messages[0].as_bytes());

    let cache = ObjectCache::new(8 << 20);
    let view = open(&data, &cache);
    assert!(view.blocks.len() > 2);
    let last = view.blocks.len() - 1;
    let (projection, rounds, _) = drive(&data, &cache, &view, || view.project(last, &[], &["note"]));
    assert!(rounds <= 3, "a block and the dictionary took {rounds} fetch rounds");
    let first = 120 - view.blocks[last].rows;
    for (i, value) in projection.unwrap().derived[0].iter().enumerate() {
        assert_eq!(value, &(ProjText::Json, format!("\"{}\"", notes[(first + i) % 6]).into_bytes()));
    }

    let mut zdec = crate::BlockDecoder::new();
    let obj = crate::object::TslogObject::open(&data, &mut zdec).unwrap();
    let lines = obj.lines.as_ref().unwrap();
    assert!(lines.file.dictionary_id().is_some());
    assert!(lines.file.dictionary().is_some(), "the dictionary the view read was not kept");
    let read = lines.records(&lines.rows(0, None)).unwrap();
    assert_eq!(read[0], messages[0].as_bytes());
}

#[test]
fn rows_outside_the_span_are_left_out_before_their_lines_are_read() {
    let view = NativeView::whole(object()).unwrap();
    let blocks: Vec<_> = (0..view.blocks.len()).collect();
    let mut got = Vec::new();
    view.decode_where(&blocks, &[], &[], &[(b"user3", false, false)], (20, 60), None, None, |_, rows, _| {
        assert_eq!(rows.0.len(), rows.1.len());
        got.extend(rows.0);
        true
    })
    .unwrap();
    assert_eq!(got, (20..=60).filter(|i| i % 7 == 3).collect::<Vec<i64>>());
}

#[test]
fn field_equality_reads_back_the_stored_value_of_each_kept_row() {
    let mut rows = RowSpool::new(Spool::memory());
    for i in 0..40 {
        let actor = if i % 5 == 0 { String::new() } else { format!("user{}", i % 3) };
        let id = format!("{:016x}", i / 4);
        rows.push(&[("service", "api")], i, b"line", &[("actor", actor.as_bytes()), ("trace", id.as_bytes())]).unwrap();
    }
    let view = NativeView::whole(encode(rows)).unwrap();
    let blocks: Vec<_> = (0..view.blocks.len()).collect();
    let read = |eqs: &[(&str, &[u8])]| {
        let mut out = Vec::new();
        view.decode_where(&blocks, eqs, &[], &[], (i64::MIN, i64::MAX), None, None, |_, (ts, _, cols), _| {
            for (r, t) in ts.iter().enumerate() {
                out.push((*t, cols.iter().map(|(n, v)| (n.clone(), v[r].clone())).collect::<Vec<_>>()));
            }
            true
        }).unwrap();
        out
    };
    let all = read(&[]);
    for eqs in [&[("actor", b"user1".as_slice())][..], &[("trace", b"0000000000000003")], &[("actor", b"user2"), ("trace", b"0000000000000005")]] {
        let expected: Vec<_> = all.iter().filter(|(_, cols)| eqs.iter().all(|(k, v)| {
            cols.iter().any(|(n, x)| n == k && (x == v || x.is_empty()))
        })).cloned().collect();
        assert!(!expected.is_empty());
        assert_eq!(read(eqs), expected);
    }
}

#[test]
fn a_field_bloom_larger_than_its_column_is_left_out() {
    let mut rows = RowSpool::new(Spool::memory());
    for i in 0..2000i64 {
        let (n, k) = ((1_600_000_000_000 + i * 37).to_string(), if i % 2 == 0 { "a" } else { "b" });
        rows.push(&[("service", "api")], i, b"line", &[("n", n.as_bytes()), ("k", k.as_bytes())]).unwrap();
    }
    let view = NativeView::whole(encode(rows)).unwrap();
    assert!(view.column_may_hold("n", b"1").unwrap().iter().all(|&m| m));
    assert!(view.column_may_hold("k", b"zzz").unwrap().iter().all(|&m| !m));
}

#[test]
fn stored_fields_filter_empty_values_without_falling_back_to_rows() {
    let mut rows = RowSpool::new(Spool::memory());
    for i in 0..40 {
        let actor = if i % 5 == 0 { String::new() } else { format!("user{}", i % 3) };
        rows.push(&[("service", "api")], i, b"line", &[("actor", actor.as_bytes())]).unwrap();
    }
    let mut view = NativeView::whole(encode(rows)).unwrap();
    view.fields_stored = true;
    let blocks: Vec<_> = (0..view.blocks.len()).collect();
    for (target, want) in [(b"user1".as_slice(), (0..40).filter(|i| i % 5 != 0 && i % 3 == 1).collect::<Vec<i64>>()), (b"", (0..40).step_by(5).collect())] {
        let mut got = Vec::new();
        let (fallback, _, _) = view.visit_fields_with_line_eq(&blocks, &["actor"], None, &[("actor", target)], &[], &[], (i64::MIN, i64::MAX), |_, t, v| {
            assert_eq!(v[0], target);
            got.push(t);
            true
        }).unwrap();
        assert!(fallback.is_empty());
        assert_eq!(got, want);
    }
}
