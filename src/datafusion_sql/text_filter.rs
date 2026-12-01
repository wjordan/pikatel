use super::Push;
use datafusion::{
    arrow::{
        array::{Array, BooleanArray},
        datatypes::DataType,
    },
    common::{ScalarValue, cast::as_string_array},
    functions::utils::make_scalar_function,
    logical_expr::{Expr, ScalarUDF, Volatility, create_udf, expr::ScalarFunction, function::Hint},
};
use std::sync::Arc;

pub(super) fn has_word() -> ScalarUDF {
    let eval = make_scalar_function(
        |args| {
            let text = as_string_array(&args[0])?;
            let words = as_string_array(&args[1])?;
            let result = text
                .iter()
                .cycle()
                .zip(words.iter().cycle())
                .take(text.len().max(words.len()))
                .map(|(text, word)| {
                    let (text, word) = (text?, word?);
                    if word.len() > text.len() {
                        return Some(false);
                    }
                    let folded = word.to_ascii_lowercase();
                    Some(crate::text::needle_in(
                        text.as_bytes(),
                        folded.as_bytes(),
                        true,
                        word.bytes().any(|b| b.is_ascii_alphabetic()),
                    ))
                })
                .collect::<BooleanArray>();
            Ok(Arc::new(result))
        },
        vec![Hint::AcceptsSingular; 2],
    );
    create_udf(
        "has_word",
        vec![DataType::Utf8, DataType::Utf8],
        DataType::Boolean,
        Volatility::Immutable,
        Arc::new(eval),
    )
}

pub(super) fn pushed(f: &ScalarFunction) -> Option<Push> {
    let [column, Expr::Literal(value, _)] = f.args.as_slice() else {
        return None;
    };
    // DataFusion may coerce a string column to another Arrow string representation.
    let column = match column {
        Expr::Cast(c)
            if matches!(
                c.field.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            ) =>
        {
            &*c.expr
        }
        column => column,
    };
    if !matches!(column, Expr::Column(c) if matches!(c.name.as_str(), "line" | "_msg")) {
        return None;
    }
    let (ScalarValue::Utf8(Some(needle))
    | ScalarValue::LargeUtf8(Some(needle))
    | ScalarValue::Utf8View(Some(needle))) = value
    else {
        return None;
    };
    match f.name() {
        "has_word" if !needle.is_empty() => Some(Push::Word(needle.clone())),
        "contains" if !needle.is_empty() => Some(Push::Substring(needle.clone())),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::super::tests::{db, rows};
    use crate::logs::{LogEntry, StreamData};

    #[test]
    fn indexed_text_predicates_agree_with_sql_on_head_and_stored_rows() {
        let (db, dir) = db("text-filter");
        let lines = [
            "net_timeout",
            "TIMEOUT!",
            "éTimeout.",
            "timeouts",
            "timeout",
        ];
        db.append_logs_owned(
            "t",
            vec![StreamData {
                labels: vec![],
                entries: lines
                    .iter()
                    .enumerate()
                    .map(|(i, s)| LogEntry {
                        t: i as i64,
                        line: s.to_string(),
                        fields: Default::default(),
                    })
                    .collect(),
            }],
        )
        .unwrap();
        for stored in [false, true] {
            if stored {
                db.flush_all("t").unwrap();
            }
            let scan = rows(
                &db,
                "SELECT has_word(line, 'TimEOut'), contains(_msg, 'timeout') FROM logs ORDER BY t",
            );
            let expected = [
                (false, true),
                (true, false),
                (true, false),
                (false, true),
                (true, true),
            ];
            for (cells, (word, substring)) in scan.iter().zip(expected) {
                assert_eq!(
                    cells,
                    &[Some(word.to_string()), Some(substring.to_string())]
                );
            }
            assert_eq!(scan.len(), lines.len());
            for (predicate, expected) in [
                ("has_word(line, 'TimEOut')", "1,2,4"),
                ("contains(_msg, 'timeout')", "0,3,4"),
                ("has_word(line, 'timeout') AND contains(line, 'TIME')", "1"),
                (
                    "NOT has_word(line, 'timeout') OR contains(line, 'TIME')",
                    "0,1,3",
                ),
                ("has_word(line, '')", ""),
                ("contains(line, '')", "0,1,2,3,4"),
            ] {
                let hits = rows(
                    &db,
                    &format!("SELECT t FROM logs WHERE {predicate} ORDER BY t"),
                );
                let times: Vec<_> = hits.iter().map(|r| r[0].as_deref().unwrap()).collect();
                assert_eq!(times.join(","), expected, "{predicate}, stored={stored}");
            }
            assert_eq!(
                rows(
                    &db,
                    "SELECT t FROM logs WHERE has_word(line, 'timeout') AND t >= 4 LIMIT 1"
                ),
                vec![vec![Some("4".into())]]
            );
        }
        for predicate in ["has_word(line, 'timeout')", "contains(_msg, 'timeout')"] {
            let explain = rows(
                &db,
                &format!("EXPLAIN SELECT t FROM logs WHERE {predicate}"),
            );
            let plan = explain
                .iter()
                .find(|r| r[0].as_deref() == Some("physical_plan"))
                .unwrap()[1]
                .as_deref()
                .unwrap();
            assert!(
                plan.contains("SignalScan")
                    && !plan.contains("FilterExec")
                    && !plan.contains("filters=[]"),
                "{plan}"
            );
        }
        assert_eq!(
            rows(
                &db,
                "SELECT has_word('TIMEOUT!', 'timeout'), has_word(NULL, 'timeout'), has_word('timeout', NULL)"
            ),
            vec![vec![Some("true".into()), None, None]]
        );
        std::fs::remove_dir_all(dir).unwrap();
    }
}
