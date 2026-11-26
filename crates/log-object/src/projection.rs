/// Uses the same path and scalar representation as compressed-field projection.
pub fn first_field_value(raw: &[u8], path: &str) -> Option<Vec<u8>> {
    let mut value = None;
    zform::raw_field_values(raw, path, &mut |v| {
        if value.is_none() {
            value = Some(v.to_vec());
        }
    });
    value
}

/// Whether a projected path is present in a compressed message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjText {
    Absent,
    Json,
}
