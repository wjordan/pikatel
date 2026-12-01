/// Whether a projected path is present in a compressed message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjText {
    Absent,
    Json,
}
