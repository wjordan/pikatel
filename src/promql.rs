//! PromQL subset behind `/api/v1/query` and `/api/v1/query_range`.
//!
//! Each selector's samples are fetched once for the whole query window and every step is then
//! evaluated from memory. Unsupported syntax fails at parse time with a message naming it.

use crate::metrics::{
    LabelMatcher, Labels, MatchOp, MetricsStore, STALE_NAN_BITS, Sample, SeriesData, labels_key,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use crate::text::json_str;
use crate::resources::{QueryMemory, Reservation};
use crate::server::{Body, BodySink};

mod prepared_threshold;
mod prepared_range;
mod stats;

use stats::RangeOp;

const LOOKBACK_MS: i64 = 5 * 60_000;
const MAX_POINTS: i64 = 11_000;
const DEFAULT_STEP_MS: i64 = 15_000;

// ============================================================================
// Lexer
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Num(f64),
    Dur(i64),
    Str(String),
    P(&'static str),
    Eof,
}

const PUNCT: &[&str] = &[
    "==", "!=", ">=", "<=", "=~", "!~", "(", ")", "{", "}", "[", "]", ",", ":", "@", "+", "-", "*",
    "/", "%", "^", ">", "<", "=",
];

fn parse_duration(s: &str) -> Option<i64> {
    let (mut rest, mut total) = (s, 0i64);
    if rest.is_empty() {
        return None;
    }
    while !rest.is_empty() {
        let n = rest.find(|c: char| !c.is_ascii_digit()).filter(|&n| n > 0)?;
        let v: i64 = rest[..n].parse().ok()?;
        rest = &rest[n..];
        let (unit, len) = [("ms", 1), ("s", 1_000), ("m", 60_000), ("h", 3_600_000), ("d", 86_400_000), ("w", 604_800_000), ("y", 31_536_000_000)]
            .into_iter()
            .find(|(u, _)| rest.starts_with(u))
            .map(|(u, ms)| (ms, u.len()))?;
        total = total.checked_add(v.checked_mul(unit)?)?;
        rest = &rest[len..];
    }
    Some(total)
}

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = src.chars().collect();
    let (mut i, mut out) = (0, Vec::new());
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch == '#' {
            while i < c.len() && c[i] != '\n' {
                i += 1;
            }
        } else if ch.is_ascii_digit() || (ch == '.' && c.get(i + 1).is_some_and(char::is_ascii_digit)) {
            let st = i;
            while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '.') {
                i += 1;
                let mantissa = c[st..i - 1].iter().all(|x| x.is_ascii_digit() || *x == '.');
                if matches!(c[i - 1], 'e' | 'E')
                    && mantissa
                    && matches!(c.get(i), Some('+' | '-'))
                    && c.get(i + 1).is_some_and(char::is_ascii_digit)
                {
                    i += 1;
                }
            }
            let w: String = c[st..i].iter().collect();
            out.push(if let Ok(v) = w.parse::<f64>() {
                Tok::Num(v)
            } else if let Some(h) = w.strip_prefix("0x").or_else(|| w.strip_prefix("0X")) {
                Tok::Num(i64::from_str_radix(h, 16).map_err(|_| format!("bad number `{w}`"))? as f64)
            } else {
                Tok::Dur(parse_duration(&w).ok_or_else(|| format!("bad number or duration `{w}`"))?)
            });
        } else if ch.is_ascii_alphabetic() || ch == '_' {
            let st = i;
            while i < c.len() && (c[i].is_ascii_alphanumeric() || c[i] == '_' || c[i] == ':') {
                i += 1;
            }
            out.push(Tok::Ident(c[st..i].iter().collect()));
        } else if matches!(ch, '"' | '\'' | '`') {
            i += 1;
            let mut s = String::new();
            loop {
                let &x = c.get(i).ok_or("unterminated string literal")?;
                i += 1;
                if x == ch {
                    break;
                }
                if x != '\\' || ch == '`' {
                    s.push(x);
                    continue;
                }
                let &e = c.get(i).ok_or("unterminated string literal")?;
                i += 1;
                s.push(match e {
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    'a' => '\x07',
                    'b' => '\x08',
                    'f' => '\x0c',
                    'v' => '\x0b',
                    '\\' | '"' | '\'' => e,
                    _ => return Err(format!("unsupported string escape `\\{e}`")),
                });
            }
            out.push(Tok::Str(s));
        } else {
            let two: String = c[i..(i + 2).min(c.len())].iter().collect();
            let p = PUNCT
                .iter()
                .find(|p| two.starts_with(**p))
                .ok_or_else(|| format!("unexpected character `{ch}`"))?;
            out.push(Tok::P(*p));
            i += p.len();
        }
    }
    out.push(Tok::Eof);
    Ok(out)
}

fn desc(t: &Tok) -> String {
    match t {
        Tok::Ident(s) => format!("`{s}`"),
        Tok::Num(v) => format!("number {v}"),
        Tok::Dur(_) => "duration".into(),
        Tok::Str(s) => format!("string {s:?}"),
        Tok::P(p) => format!("`{p}`"),
        Tok::Eof => "end of input".into(),
    }
}

// ============================================================================
// AST + parser
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ty {
    Scalar,
    Vector,
    Matrix,
    Str,
}

const S: Ty = Ty::Scalar;
const V: Ty = Ty::Vector;
const M: Ty = Ty::Matrix;

fn ty_name(t: Ty) -> &'static str {
    match t {
        Ty::Scalar => "scalar",
        Ty::Vector => "instant vector",
        Ty::Matrix => "range vector",
        Ty::Str => "string",
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Eq,
    Ne,
    Gt,
    Lt,
    Ge,
    Le,
    And,
    Or,
    Unless,
}

impl BinOp {
    fn is_cmp(self) -> bool {
        matches!(self, BinOp::Eq | BinOp::Ne | BinOp::Gt | BinOp::Lt | BinOp::Ge | BinOp::Le)
    }

    fn is_set(self) -> bool {
        matches!(self, BinOp::And | BinOp::Or | BinOp::Unless)
    }

    /// Arithmetic result, or for comparisons the lhs value and whether the comparison holds.
    fn apply(self, a: f64, b: f64) -> (f64, bool) {
        let cmp = |ok: bool| (a, ok);
        match self {
            BinOp::Add => (a + b, true),
            BinOp::Sub => (a - b, true),
            BinOp::Mul => (a * b, true),
            BinOp::Div => (a / b, true),
            BinOp::Mod => (a % b, true),
            BinOp::Pow => (a.powf(b), true),
            BinOp::Eq => cmp(a == b),
            BinOp::Ne => cmp(a != b),
            BinOp::Gt => cmp(a > b),
            BinOp::Lt => cmp(a < b),
            BinOp::Ge => cmp(a >= b),
            BinOp::Le => cmp(a <= b),
            BinOp::And | BinOp::Or | BinOp::Unless => unreachable!("set op handled separately"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum GroupCard {
    OneToOne,
    ManyToOne(Vec<String>),
    OneToMany(Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct VectorMatching {
    on: bool,
    labels: Vec<String>,
    card: GroupCard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AggOp {
    Sum,
    Avg,
    Min,
    Max,
    Count,
    Group,
    Topk,
    Bottomk,
    Stddev,
    Stdvar,
    Quantile,
    Median,
    Zscore,
    OutliersMad,
    OutliersIqr,
}

impl AggOp {
    fn has_param(self) -> bool {
        matches!(
            self,
            AggOp::Topk | AggOp::Bottomk | AggOp::Quantile | AggOp::OutliersMad | AggOp::OutliersIqr
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Func {
    Rate,
    Increase,
    Irate,
    Delta,
    Idelta,
    Deriv,
    AvgOT,
    SumOT,
    MinOT,
    MaxOT,
    CountOT,
    LastOT,
    StddevOT,
    StdvarOT,
    QuantileOT,
    MadOT,
    MedianOT,
    ZscoreOT,
    PredictLinear,
    Changes,
    Resets,
    DoubleExpSmooth,
    ShareGtOT,
    ShareLeOT,
    HistogramQuantile,
    Abs,
    Ceil,
    Floor,
    Exp,
    Ln,
    Log2,
    Log10,
    Sqrt,
    Sgn,
    Round,
    ClampMin,
    ClampMax,
    Clamp,
    Absent,
    Vector,
    Time,
    Scalar,
    Sort,
    SortDesc,
}

/// name, function, argument types, required argument count.
const FUNCS: &[(&str, Func, &[Ty], usize)] = &[
    ("rate", Func::Rate, &[M], 1),
    ("increase", Func::Increase, &[M], 1),
    ("irate", Func::Irate, &[M], 1),
    ("delta", Func::Delta, &[M], 1),
    ("idelta", Func::Idelta, &[M], 1),
    ("deriv", Func::Deriv, &[M], 1),
    ("avg_over_time", Func::AvgOT, &[M], 1),
    ("sum_over_time", Func::SumOT, &[M], 1),
    ("min_over_time", Func::MinOT, &[M], 1),
    ("max_over_time", Func::MaxOT, &[M], 1),
    ("count_over_time", Func::CountOT, &[M], 1),
    ("last_over_time", Func::LastOT, &[M], 1),
    ("stddev_over_time", Func::StddevOT, &[M], 1),
    ("stdvar_over_time", Func::StdvarOT, &[M], 1),
    ("quantile_over_time", Func::QuantileOT, &[S, M], 2),
    ("mad_over_time", Func::MadOT, &[M], 1),
    ("median_over_time", Func::MedianOT, &[M], 1),
    ("zscore_over_time", Func::ZscoreOT, &[M], 1),
    ("predict_linear", Func::PredictLinear, &[M, S], 2),
    ("changes", Func::Changes, &[M], 1),
    ("resets", Func::Resets, &[M], 1),
    ("holt_winters", Func::DoubleExpSmooth, &[M, S, S], 3),
    ("double_exponential_smoothing", Func::DoubleExpSmooth, &[M, S, S], 3),
    ("share_gt_over_time", Func::ShareGtOT, &[M, S], 2),
    ("share_le_over_time", Func::ShareLeOT, &[M, S], 2),
    ("histogram_quantile", Func::HistogramQuantile, &[S, V], 2),
    ("abs", Func::Abs, &[V], 1),
    ("ceil", Func::Ceil, &[V], 1),
    ("floor", Func::Floor, &[V], 1),
    ("exp", Func::Exp, &[V], 1),
    ("ln", Func::Ln, &[V], 1),
    ("log2", Func::Log2, &[V], 1),
    ("log10", Func::Log10, &[V], 1),
    ("sqrt", Func::Sqrt, &[V], 1),
    ("sgn", Func::Sgn, &[V], 1),
    ("round", Func::Round, &[V, S], 1),
    ("clamp_min", Func::ClampMin, &[V, S], 2),
    ("clamp_max", Func::ClampMax, &[V, S], 2),
    ("clamp", Func::Clamp, &[V, S, S], 3),
    ("absent", Func::Absent, &[V], 1),
    ("vector", Func::Vector, &[S], 1),
    ("time", Func::Time, &[], 0),
    ("scalar", Func::Scalar, &[V], 1),
    ("sort", Func::Sort, &[V], 1),
    ("sort_desc", Func::SortDesc, &[V], 1),
];

#[derive(Clone, Debug)]
enum Expr {
    Num(f64),
    Str(String),
    Sel(usize),
    Subquery { id: usize, expr: Box<Expr>, range: i64, step: Option<i64> },
    Offset { expr: Box<Expr>, offset: i64 },
    Neg(Box<Expr>),
    Call(Func, Vec<Expr>),
    RangeTransform { id: usize, op: RangeOp, param: Option<Box<Expr>>, expr: Box<Expr> },
    QuantilesAgg { label: String, phis: Vec<Expr>, without: bool, labels: Vec<String>, expr: Box<Expr> },
    QuantilesOT { label: String, phis: Vec<Expr>, expr: Box<Expr> },
    LabelReplace { expr: Box<Expr>, dst: String, repl: String, src: String, re: Regex },
    Agg { op: AggOp, param: Option<Box<Expr>>, without: bool, labels: Vec<String>, expr: Box<Expr> },
    Bin { op: BinOp, ret_bool: bool, matching: Option<VectorMatching>, lhs: Box<Expr>, rhs: Box<Expr> },
}

impl Expr {
    // Each AST node can retain its inputs while building a vector, signature table,
    // grouping map or sort scratch. Label replacement can expand each input string.
    fn workspace_units(&self) -> usize {
        let children = match self {
            Self::Neg(e) | Self::Offset { expr: e, .. } => e.workspace_units(),
            Self::Subquery { expr, .. } => expr.workspace_units().saturating_add(1),
            Self::Bin { lhs, rhs, .. } => lhs.workspace_units().saturating_add(rhs.workspace_units()),
            Self::Agg { expr, param, .. } | Self::RangeTransform { expr, param, .. } => {
                expr.workspace_units().saturating_add(param.as_deref().map_or(0, Self::workspace_units))
            }
            Self::QuantilesAgg { phis, expr, .. } | Self::QuantilesOT { phis, expr, .. } => {
                let ps = phis.iter().fold(0usize, |n, e| n.saturating_add(e.workspace_units()));
                expr.workspace_units().saturating_mul(phis.len().max(1)).saturating_add(ps)
            }
            Self::Call(_, args) => args.iter().fold(0usize, |n, e| n.saturating_add(e.workspace_units())),
            Self::LabelReplace { expr, dst, repl, .. } => expr.workspace_units()
                .saturating_mul(repl.len().saturating_add(dst.len()).saturating_add(2)),
            _ => 0,
        };
        children.saturating_add(1)
    }
}

#[derive(Clone, Debug)]
struct SelSpec {
    matchers: Vec<LabelMatcher>,
    range: Option<i64>,
    offset: i64,
}

#[derive(Clone, Copy, Debug)]
struct SelBound {
    lo: i64,
    hi: i64,
    latest: bool,
}

#[derive(Clone, Copy, Debug)]
struct GridSpec {
    start: i64,
    end: i64,
    step: i64,
}

struct QueryPlan {
    sels: Vec<SelBound>,
    subqueries: Vec<GridSpec>,
    range_transforms: Vec<GridSpec>,
}

/// First and last timestamps aligned to `step` strictly inside `(lo, hi]` (in ms).
fn aligned_subquery_span(lo: i128, hi: i128, step: i64) -> (i128, i128) {
    let s = step.max(1) as i128;
    let first = lo + (s - lo.rem_euclid(s));
    let last = hi - hi.rem_euclid(s);
    (first, last)
}

/// A parsed query: the expression plus every selector it reads, indexed by `Expr::Sel`.
#[derive(Debug)]
pub struct Query {
    expr: Expr,
    sels: Vec<SelSpec>,
    subqueries: usize,
    range_transforms: usize,
    ty: Ty,
}

impl Query {
    fn supports_range(&self) -> bool { matches!(self.ty, Ty::Scalar | Ty::Vector) }

    fn plan(&self, start: i64, end: i64, step: i64) -> QueryPlan {
        let mut plan = QueryPlan {
            sels: vec![SelBound { lo: i64::MIN, hi: i64::MAX, latest: false }; self.sels.len()],
            subqueries: vec![GridSpec { start, end, step: step.max(1) }; self.subqueries],
            range_transforms: vec![GridSpec { start, end, step: step.max(1) }; self.range_transforms],
        };
        self.plan_expr(&self.expr, start, end, step.max(1), false, &mut plan);
        plan
    }

    fn plan_expr(&self, e: &Expr, start: i64, end: i64, step: i64, in_subquery: bool, plan: &mut QueryPlan) {
        match e {
            Expr::Num(_) | Expr::Str(_) => {}
            Expr::Sel(id) => {
                let s = &self.sels[*id];
                let back = s.range.unwrap_or(LOOKBACK_MS);
                let lo = start.saturating_sub(s.offset).saturating_sub(back).saturating_add(1);
                let hi = end.saturating_sub(s.offset);
                let latest = !in_subquery && s.range.is_none() && start == end;
                plan.sels[*id] = SelBound { lo, hi, latest };
            }
            Expr::Offset { expr, offset } => {
                self.plan_expr(expr, start.saturating_sub(*offset), end.saturating_sub(*offset), step, in_subquery, plan);
            }
            Expr::Subquery { id, expr, range, step: sub_step } => {
                let eff_step = sub_step.unwrap_or(step).max(1);
                plan.subqueries[*id] = GridSpec { start, end, step: eff_step };
                let (first, last) = aligned_subquery_span(start as i128 - *range as i128, end as i128, eff_step);
                let (inner_lo, inner_hi) = if first <= last {
                    (first.clamp(i64::MIN as i128, i64::MAX as i128) as i64,
                     last.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
                } else {
                    (start.saturating_sub(*range), end)
                };
                self.plan_expr(expr, inner_lo, inner_hi, eff_step, true, plan);
            }
            Expr::RangeTransform { id, param, expr, .. } => {
                plan.range_transforms[*id] = GridSpec { start, end, step };
                if let Some(p) = param {
                    self.plan_expr(p, start, end, step, in_subquery, plan);
                }
                self.plan_expr(expr, start, end, step, in_subquery, plan);
            }
            Expr::Neg(x) | Expr::LabelReplace { expr: x, .. } => {
                self.plan_expr(x, start, end, step, in_subquery, plan);
            }
            Expr::Agg { param, expr, .. } => {
                if let Some(p) = param {
                    self.plan_expr(p, start, end, step, in_subquery, plan);
                }
                self.plan_expr(expr, start, end, step, in_subquery, plan);
            }
            Expr::QuantilesAgg { phis, expr, .. } | Expr::QuantilesOT { phis, expr, .. } => {
                for p in phis {
                    self.plan_expr(p, start, end, step, in_subquery, plan);
                }
                self.plan_expr(expr, start, end, step, in_subquery, plan);
            }
            Expr::Call(_, args) => {
                for a in args {
                    self.plan_expr(a, start, end, step, in_subquery, plan);
                }
            }
            Expr::Bin { lhs, rhs, .. } => {
                self.plan_expr(lhs, start, end, step, in_subquery, plan);
                self.plan_expr(rhs, start, end, step, in_subquery, plan);
            }
        }
    }

    pub(crate) fn head_selections(&self, times: Option<(i64, i64)>) -> Vec<crate::fleet::HeadSelection> {
        let bounds = times.map(|(start, end)| self.plan(start, end, DEFAULT_STEP_MS).sels);
        self.sels.iter().enumerate().map(|(id, s)| {
            let (min_t, max_t, latest) = match &bounds {
                None => (i64::MIN, i64::MAX, false),
                Some(bs) => (bs[id].lo, bs[id].hi, bs[id].latest),
            };
            crate::fleet::HeadSelection {
                min_t,
                max_t,
                latest,
                matchers: s.matchers.iter()
                    .filter(|m| matches!(m.op, MatchOp::Eq | MatchOp::NotEq)).cloned().collect(),
            }
        }).collect()
    }
}

pub fn parse(src: &str) -> Result<Query, String> {
    let mut p = Parser { t: lex(src)?, i: 0, sels: Vec::new(), subqueries: 0, range_transforms: 0 };
    if p.peek() == &Tok::Eof {
        return Err("empty query".into());
    }
    let expr = p.expr(0)?;
    if p.peek() != &Tok::Eof {
        return Err(format!("unexpected {} after expression", desc(p.peek())));
    }
    let ty = p.ty(&expr);
    Ok(Query { expr, sels: p.sels, subqueries: p.subqueries, range_transforms: p.range_transforms, ty })
}

struct Parser {
    t: Vec<Tok>,
    i: usize,
    sels: Vec<SelSpec>,
    subqueries: usize,
    range_transforms: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.t[self.i]
    }

    fn next(&mut self) -> Tok {
        let t = self.t[self.i].clone();
        self.i = (self.i + 1).min(self.t.len() - 1);
        t
    }

    fn eat(&mut self, p: &str) -> bool {
        let hit = matches!(self.peek(), Tok::P(x) if *x == p);
        if hit {
            self.i += 1;
        }
        hit
    }

    fn eat_ident(&mut self, w: &str) -> bool {
        let hit = matches!(self.peek(), Tok::Ident(x) if x == w);
        if hit {
            self.i += 1;
        }
        hit
    }

    fn expect(&mut self, p: &str) -> Result<(), String> {
        if self.eat(p) { Ok(()) } else { Err(format!("expected `{p}`, found {}", desc(self.peek()))) }
    }

    fn ty(&self, e: &Expr) -> Ty {
        match e {
            Expr::Num(_) => Ty::Scalar,
            Expr::Str(_) => Ty::Str,
            Expr::Sel(id) => if self.sels[*id].range.is_some() { Ty::Matrix } else { Ty::Vector },
            Expr::Subquery { .. } => Ty::Matrix,
            Expr::Offset { expr, .. } | Expr::Neg(expr) => self.ty(expr),
            Expr::Call(Func::Time | Func::Scalar, _) => Ty::Scalar,
            Expr::Call(..)
            | Expr::RangeTransform { .. }
            | Expr::QuantilesAgg { .. }
            | Expr::QuantilesOT { .. }
            | Expr::LabelReplace { .. }
            | Expr::Agg { .. } => Ty::Vector,
            Expr::Bin { lhs, rhs, .. } => {
                if self.ty(lhs) == Ty::Vector || self.ty(rhs) == Ty::Vector { Ty::Vector } else { Ty::Scalar }
            }
        }
    }

    fn operand(&self, e: &Expr, what: &str) -> Result<(), String> {
        match self.ty(e) {
            Ty::Scalar | Ty::Vector => Ok(()),
            t => Err(format!("{what} operand must be a scalar or instant vector, got {}", ty_name(t))),
        }
    }

    fn bin(&self, op: BinOp, ret_bool: bool, matching: Option<VectorMatching>, lhs: Expr, rhs: Expr) -> Result<Expr, String> {
        self.operand(&lhs, "binary")?;
        self.operand(&rhs, "binary")?;
        if op.is_set() && (self.ty(&lhs) != Ty::Vector || self.ty(&rhs) != Ty::Vector) {
            return Err("set binary operators (`and`, `or`, `unless`) require instant vector operands".into());
        }
        if matching.is_some() && (self.ty(&lhs) != Ty::Vector || self.ty(&rhs) != Ty::Vector) {
            return Err("vector matching modifiers are only allowed between instant vectors".into());
        }
        if op.is_cmp() && !ret_bool && self.ty(&lhs) == Ty::Scalar && self.ty(&rhs) == Ty::Scalar {
            return Err("comparisons between scalars must use the bool modifier".into());
        }
        Ok(Expr::Bin { op, ret_bool, matching, lhs: Box::new(lhs), rhs: Box::new(rhs) })
    }

    fn binop(&self) -> Option<(BinOp, u8)> {
        match self.peek() {
            Tok::Ident(w) => match w.as_str() {
                "or" => Some((BinOp::Or, 1)),
                "and" => Some((BinOp::And, 2)),
                "unless" => Some((BinOp::Unless, 2)),
                _ => None,
            },
            Tok::P(p) => Some(match *p {
                "==" => (BinOp::Eq, 3),
                "!=" => (BinOp::Ne, 3),
                ">" => (BinOp::Gt, 3),
                "<" => (BinOp::Lt, 3),
                ">=" => (BinOp::Ge, 3),
                "<=" => (BinOp::Le, 3),
                "+" => (BinOp::Add, 4),
                "-" => (BinOp::Sub, 4),
                "*" => (BinOp::Mul, 5),
                "/" => (BinOp::Div, 5),
                "%" => (BinOp::Mod, 5),
                _ => return None,
            }),
            _ => None,
        }
    }

    fn label_list(&mut self) -> Result<Vec<String>, String> {
        self.expect("(")?;
        let mut labels = Vec::new();
        while !self.eat(")") {
            let Tok::Ident(l) = self.next() else { return Err("expected a label name in label list".into()) };
            labels.push(l);
            if !self.eat(",") {
                self.expect(")")?;
                break;
            }
        }
        Ok(labels)
    }

    fn vector_matching(&mut self, is_set: bool) -> Result<Option<VectorMatching>, String> {
        let on = if self.eat_ident("on") {
            Some(true)
        } else if self.eat_ident("ignoring") {
            Some(false)
        } else {
            None
        };
        let Some(on) = on else {
            if let Tok::Ident(w) = self.peek() {
                if matches!(w.as_str(), "group_left" | "group_right") {
                    return Err(format!("`{w}` requires `on(...)` or `ignoring(...)`"));
                }
            }
            return Ok(None);
        };
        let labels = self.label_list()?;
        let card = if self.eat_ident("group_left") {
            if is_set {
                return Err("`group_left` is not allowed on set operators (`and`, `or`, `unless`)".into());
            }
            let include = if matches!(self.peek(), Tok::P("(")) { self.label_list()? } else { Vec::new() };
            if on {
                for l in &include {
                    if labels.contains(l) {
                        return Err(format!("label `{l}` must not appear in both `on` and `group_left`"));
                    }
                }
            }
            GroupCard::ManyToOne(include)
        } else if self.eat_ident("group_right") {
            if is_set {
                return Err("`group_right` is not allowed on set operators (`and`, `or`, `unless`)".into());
            }
            let include = if matches!(self.peek(), Tok::P("(")) { self.label_list()? } else { Vec::new() };
            if on {
                for l in &include {
                    if labels.contains(l) {
                        return Err(format!("label `{l}` must not appear in both `on` and `group_right`"));
                    }
                }
            }
            GroupCard::OneToMany(include)
        } else {
            GroupCard::OneToOne
        };
        Ok(Some(VectorMatching { on, labels, card }))
    }

    /// Precedence climbing over the left-associative operators; `^` and unary signs live in `unary`.
    fn expr(&mut self, min: u8) -> Result<Expr, String> {
        let mut lhs = self.unary()?;
        loop {
            if let Tok::Ident(w) = self.peek() {
                if w == "atan2" {
                    return Err("binary operator `atan2` is not supported".into());
                }
            }
            let Some((op, prec)) = self.binop() else { break };
            if prec < min {
                break;
            }
            self.i += 1;
            let ret_bool = op.is_cmp() && self.eat_ident("bool");
            let matching = self.vector_matching(op.is_set())?;
            let rhs = self.expr(prec + 1)?;
            lhs = self.bin(op, ret_bool, matching, lhs, rhs)?;
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<Expr, String> {
        if self.eat("-") {
            let e = self.unary()?;
            self.operand(&e, "unary")?;
            return Ok(match e {
                Expr::Num(v) => Expr::Num(-v),
                e => Expr::Neg(Box::new(e)),
            });
        }
        if self.eat("+") {
            return self.unary();
        }
        let base = self.postfix()?;
        if self.eat("^") {
            let matching = self.vector_matching(false)?;
            let rhs = self.unary()?;
            return self.bin(BinOp::Pow, false, matching, base, rhs);
        }
        Ok(base)
    }

    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            if self.eat("[") {
                let Tok::Dur(d) = self.next() else { return Err("expected a duration inside `[...]`".into()) };
                if d <= 0 {
                    return Err("range must be positive".into());
                }
                if self.eat(":") {
                    let step = if self.eat("]") {
                        None
                    } else {
                        let Tok::Dur(s) = self.next() else {
                            return Err("expected a duration or `]` after `:` in subquery".into());
                        };
                        self.expect("]")?;
                        if s <= 0 {
                            return Err("subquery step must be positive".into());
                        }
                        if d as i128 / s as i128 > MAX_POINTS as i128 {
                            return Err("exceeded maximum resolution of 11,000 points per subquery".into());
                        }
                        Some(s)
                    };
                    if !matches!(self.ty(&e), Ty::Vector | Ty::Scalar) {
                        return Err(format!("subquery expects scalar or instant vector, got {}", ty_name(self.ty(&e))));
                    }
                    let id = self.subqueries;
                    self.subqueries += 1;
                    e = Expr::Subquery { id, expr: Box::new(e), range: d, step };
                    continue;
                }
                self.expect("]")?;
                let Expr::Sel(id) = e else {
                    return Err("range selector without `:` is only valid on series selectors; use `[range:step]` for subqueries".into());
                };
                if self.sels[id].range.is_some() {
                    return Err("range selector already applied; use `[range:step]` for subqueries".into());
                }
                self.sels[id].range = Some(d);
                continue;
            }
            if self.eat_ident("offset") {
                let neg = self.eat("-");
                let Tok::Dur(d) = self.next() else { return Err("expected a duration after `offset`".into()) };
                let off = if neg { -d } else { d };
                if let Expr::Sel(id) = e {
                    self.sels[id].offset = self.sels[id].offset.saturating_add(off);
                } else {
                    e = Expr::Offset { expr: Box::new(e), offset: off };
                }
                continue;
            }
            if self.eat("@") {
                return Err("the `@` modifier is not supported".into());
            }
            break;
        }
        Ok(e)
    }

    fn primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Tok::Num(v) => Ok(Expr::Num(v)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::P("(") => {
                let e = self.expr(0)?;
                self.expect(")")?;
                Ok(e)
            }
            Tok::P("{") => self.selector(None),
            Tok::Ident(w) => {
                if w.eq_ignore_ascii_case("inf") {
                    return Ok(Expr::Num(f64::INFINITY));
                }
                if w.eq_ignore_ascii_case("nan") {
                    return Ok(Expr::Num(f64::NAN));
                }
                let starts_agg = matches!(self.peek(), Tok::P("("))
                    || matches!(self.peek(), Tok::Ident(x) if x == "by" || x == "without");
                if starts_agg {
                    if w == "quantiles" {
                        return self.quantiles_agg();
                    }
                    let op = match w.as_str() {
                        "sum" => Some(AggOp::Sum),
                        "avg" => Some(AggOp::Avg),
                        "min" => Some(AggOp::Min),
                        "max" => Some(AggOp::Max),
                        "count" => Some(AggOp::Count),
                        "group" => Some(AggOp::Group),
                        "topk" => Some(AggOp::Topk),
                        "bottomk" => Some(AggOp::Bottomk),
                        "stddev" => Some(AggOp::Stddev),
                        "stdvar" => Some(AggOp::Stdvar),
                        "quantile" => Some(AggOp::Quantile),
                        "median" => Some(AggOp::Median),
                        "zscore" => Some(AggOp::Zscore),
                        "outliers_mad" => Some(AggOp::OutliersMad),
                        "outliers_iqr" => Some(AggOp::OutliersIqr),
                        "count_values" | "limitk" | "limit_ratio" => {
                            return Err(format!("unsupported aggregation `{w}`"));
                        }
                        _ => None,
                    };
                    if let Some(op) = op {
                        return self.aggregation(op);
                    }
                }
                if matches!(self.peek(), Tok::P("(")) {
                    return self.call(&w);
                }
                if self.eat("{") {
                    return self.selector(Some(w));
                }
                self.add_sel(vec![LabelMatcher::eq("__name__", w)])
            }
            t => Err(format!("unexpected {}", desc(&t))),
        }
    }

    fn selector(&mut self, name: Option<String>) -> Result<Expr, String> {
        let mut ms: Vec<LabelMatcher> = name.into_iter().map(|n| LabelMatcher::eq("__name__", n)).collect();
        while !self.eat("}") {
            let Tok::Ident(label) = self.next() else { return Err("expected a label name in selector".into()) };
            let op = match self.next() {
                Tok::P("=") => MatchOp::Eq,
                Tok::P("!=") => MatchOp::NotEq,
                Tok::P("=~") => MatchOp::Regex,
                Tok::P("!~") => MatchOp::NotRegex,
                t => return Err(format!("expected a label matcher operator, found {}", desc(&t))),
            };
            let Tok::Str(value) = self.next() else { return Err("expected a quoted label value".into()) };
            ms.push(LabelMatcher { name: label, op, value });
            if !self.eat(",") {
                self.expect("}")?;
                break;
            }
        }
        self.add_sel(ms)
    }

    fn add_sel(&mut self, matchers: Vec<LabelMatcher>) -> Result<Expr, String> {
        let mut regexes = Vec::new();
        for m in &matchers {
            if matches!(m.op, MatchOp::Regex | MatchOp::NotRegex) {
                regexes.push((m.name.clone(), Regex::new(&m.value)?, m.op == MatchOp::NotRegex));
            }
        }
        let empty_ok = |m: &LabelMatcher| match m.op {
            MatchOp::Eq => m.value.is_empty(),
            MatchOp::NotEq => !m.value.is_empty(),
            _ => regexes.iter().any(|(n, re, neg)| n == &m.name && re.is_match("") != *neg),
        };
        if matchers.iter().all(empty_ok) {
            return Err("vector selector must contain at least one non-empty matcher".into());
        }
        self.sels.push(SelSpec { matchers, range: None, offset: 0 });
        Ok(Expr::Sel(self.sels.len() - 1))
    }

    fn grouping(&mut self) -> Result<Option<(bool, Vec<String>)>, String> {
        let without = if self.eat_ident("by") {
            false
        } else if self.eat_ident("without") {
            true
        } else {
            return Ok(None);
        };
        Ok(Some((without, self.label_list()?)))
    }

    fn aggregation(&mut self, op: AggOp) -> Result<Expr, String> {
        let mut grouping = self.grouping()?;
        self.expect("(")?;
        let param = if op.has_param() {
            let p = self.expr(0)?;
            if self.ty(&p) != Ty::Scalar {
                return Err(format!("{op:?} parameter must be a scalar"));
            }
            self.expect(",")?;
            Some(Box::new(p))
        } else {
            None
        };
        let expr = self.expr(0)?;
        self.expect(")")?;
        if self.ty(&expr) != Ty::Vector {
            return Err(format!("aggregation expects an instant vector, got {}", ty_name(self.ty(&expr))));
        }
        if grouping.is_none() {
            grouping = self.grouping()?;
        }
        let (without, labels) = grouping.unwrap_or((false, Vec::new()));
        Ok(Expr::Agg { op, param, without, labels, expr: Box::new(expr) })
    }

    fn quantiles_agg(&mut self) -> Result<Expr, String> {
        let mut grouping = self.grouping()?;
        self.expect("(")?;
        let mut args = Vec::new();
        while !self.eat(")") {
            args.push(self.expr(0)?);
            if !self.eat(",") {
                self.expect(")")?;
                break;
            }
        }
        if args.len() < 3 {
            return Err("`quantiles` expects (\"label\", phi1, ..., instant vector)".into());
        }
        let Expr::Str(label) = args.remove(0) else {
            return Err("`quantiles` first argument must be a label name string".into());
        };
        if !valid_label_name(&label) {
            return Err(format!("invalid destination label name {label:?}"));
        }
        let expr = args.pop().unwrap();
        if self.ty(&expr) != Ty::Vector {
            return Err(format!("`quantiles` last argument must be instant vector, got {}", ty_name(self.ty(&expr))));
        }
        for (k, p) in args.iter().enumerate() {
            if self.ty(p) != Ty::Scalar {
                return Err(format!("`quantiles` quantile argument {} must be scalar, got {}", k + 2, ty_name(self.ty(p))));
            }
        }
        if grouping.is_none() {
            grouping = self.grouping()?;
        }
        let (without, labels) = grouping.unwrap_or((false, Vec::new()));
        Ok(Expr::QuantilesAgg { label, phis: args, without, labels, expr: Box::new(expr) })
    }

    fn call(&mut self, name: &str) -> Result<Expr, String> {
        self.expect("(")?;
        let mut args = Vec::new();
        while !self.eat(")") {
            args.push(self.expr(0)?);
            if !self.eat(",") {
                self.expect(")")?;
                break;
            }
        }
        if name == "label_replace" {
            let tys: Vec<Ty> = args.iter().map(|a| self.ty(a)).collect();
            if tys != [V, Ty::Str, Ty::Str, Ty::Str, Ty::Str] {
                return Err("label_replace expects (instant vector, dst, replacement, src, regex) with string literals".into());
            }
            let mut strs = args[1..].iter().map(|a| match a {
                Expr::Str(s) => s.clone(),
                _ => unreachable!(),
            });
            let (dst, repl, src, re) = (strs.next().unwrap(), strs.next().unwrap(), strs.next().unwrap(), strs.next().unwrap());
            if !valid_label_name(&dst) {
                return Err(format!("invalid destination label name {dst:?}"));
            }
            let re = Regex::new(&re)?;
            let expr = Box::new(args.swap_remove(0));
            return Ok(Expr::LabelReplace { expr, dst, repl, src, re });
        }
        if name == "quantiles_over_time" {
            if args.len() < 3 {
                return Err("`quantiles_over_time` expects (\"label\", phi1, ..., range vector)".into());
            }
            let Expr::Str(label) = args.remove(0) else {
                return Err("`quantiles_over_time` first argument must be a label name string".into());
            };
            if !valid_label_name(&label) {
                return Err(format!("invalid destination label name {label:?}"));
            }
            let expr = args.pop().unwrap();
            if self.ty(&expr) != Ty::Matrix {
                return Err(format!("`quantiles_over_time` last argument must be range vector, got {}", ty_name(self.ty(&expr))));
            }
            for (k, p) in args.iter().enumerate() {
                if self.ty(p) != Ty::Scalar {
                    return Err(format!("`quantiles_over_time` quantile argument {} must be scalar, got {}", k + 2, ty_name(self.ty(p))));
                }
            }
            return Ok(Expr::QuantilesOT { label, phis: args, expr: Box::new(expr) });
        }
        if let Some((op, param_first)) = range_transform_op(name) {
            let (param, expr) = match (op, param_first) {
                (RangeOp::SmoothExponential, false) => {
                    if args.len() != 2 {
                        return Err(format!("`{name}` expects 2 arguments, got {}", args.len()));
                    }
                    let sf = args.pop().unwrap();
                    let expr = args.pop().unwrap();
                    if self.ty(&expr) != Ty::Vector {
                        return Err(format!("`{name}` argument 1 must be instant vector, got {}", ty_name(self.ty(&expr))));
                    }
                    if self.ty(&sf) != Ty::Scalar {
                        return Err(format!("`{name}` argument 2 must be scalar, got {}", ty_name(self.ty(&sf))));
                    }
                    (Some(Box::new(sf)), expr)
                }
                (RangeOp::RangeQuantile, true) => {
                    if args.len() != 2 {
                        return Err(format!("`{name}` expects 2 arguments, got {}", args.len()));
                    }
                    let expr = args.pop().unwrap();
                    let phi = args.pop().unwrap();
                    if self.ty(&phi) != Ty::Scalar {
                        return Err(format!("`{name}` argument 1 must be scalar, got {}", ty_name(self.ty(&phi))));
                    }
                    if self.ty(&expr) != Ty::Vector {
                        return Err(format!("`{name}` argument 2 must be instant vector, got {}", ty_name(self.ty(&expr))));
                    }
                    (Some(Box::new(phi)), expr)
                }
                _ => {
                    if args.len() != 1 {
                        return Err(format!("`{name}` expects 1 argument, got {}", args.len()));
                    }
                    let expr = args.pop().unwrap();
                    if self.ty(&expr) != Ty::Vector {
                        return Err(format!("`{name}` argument 1 must be instant vector, got {}", ty_name(self.ty(&expr))));
                    }
                    (None, expr)
                }
            };
            let id = self.range_transforms;
            self.range_transforms += 1;
            return Ok(Expr::RangeTransform { id, op, param, expr: Box::new(expr) });
        }
        let &(_, f, tys, required) =
            FUNCS.iter().find(|x| x.0 == name).ok_or_else(|| format!("unsupported function `{name}`"))?;
        if args.len() < required || args.len() > tys.len() {
            return Err(format!("`{name}` expects {required} to {} arguments, got {}", tys.len(), args.len()));
        }
        for (k, (a, want)) in args.iter().zip(tys).enumerate() {
            let got = self.ty(a);
            if got != *want {
                return Err(format!("`{name}` argument {} must be {}, got {}", k + 1, ty_name(*want), ty_name(got)));
            }
        }
        Ok(Expr::Call(f, args))
    }
}

fn valid_label_name(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn range_transform_op(name: &str) -> Option<(RangeOp, bool)> {
    Some(match name {
        "smooth_exponential" => (RangeOp::SmoothExponential, false),
        "range_avg" => (RangeOp::RangeAvg, false),
        "range_min" => (RangeOp::RangeMin, false),
        "range_max" => (RangeOp::RangeMax, false),
        "range_median" => (RangeOp::RangeMedian, false),
        "range_quantile" => (RangeOp::RangeQuantile, true),
        "range_stddev" => (RangeOp::RangeStddev, false),
        "running_sum" => (RangeOp::RunningSum, false),
        "running_avg" => (RangeOp::RunningAvg, false),
        "running_min" => (RangeOp::RunningMin, false),
        "running_max" => (RangeOp::RunningMax, false),
        _ => return None,
    })
}

// ============================================================================
// Evaluation
// ============================================================================

#[derive(Clone, Debug)]
struct Elem {
    labels: Labels,
    v: f64,
}

enum Value {
    Scalar(f64),
    Vector(Vec<Elem>),
}

/// One output series of a range evaluation: labels plus `(t_ms, value)` points.
pub type RangeSeries = (Labels, Vec<(i64, f64)>);

fn drop_name(mut l: Labels) -> Labels {
    l.retain(|(k, _)| k != "__name__");
    l
}

/// The value an instant selector sees at `ts`: the newest sample inside the lookback, unless stale.
fn instant_value(samples: &[Sample], ts: i64) -> Option<f64> {
    let x = samples.get(samples.partition_point(|x| x.t <= ts).checked_sub(1)?)?;
    (x.t > ts - LOOKBACK_MS && x.v.to_bits() != STALE_NAN_BITS).then_some(x.v)
}

fn label<'a>(l: &'a Labels, name: &str) -> &'a str {
    l.iter().find(|(k, _)| k == name).map_or("", |(_, v)| v.as_str())
}

/// A regex the store's literal-ish matcher evaluates exactly as Prometheus would; anything else
/// is left out of the store prefilter and checked only by `Regex` afterwards.
pub(crate) fn store_regex_exact(p: &str) -> bool {
    p.split('|').all(|alt| {
        let core = alt.strip_suffix(".*").or_else(|| alt.strip_prefix(".*")).unwrap_or(alt);
        core.chars().all(|c| c.is_alphanumeric() || "_-:/ ,=@".contains(c))
    })
}

/// Go's `math.Min`/`math.Max` propagate NaN; Rust's `f64::min`/`max` drop it.
fn go_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }
}

fn go_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }
}

/// Prometheus `extrapolatedRate`: counter-reset correction, then extrapolation of the sampled
/// interval to the window edges (capped at half a sample interval, and at the counter's zero point).
fn extrapolated(w: &[Sample], lo: i64, hi: i64, counter: bool, per_sec: bool) -> Option<f64> {
    let resets = w.windows(2).filter(|p| counter && p[1].v < p[0].v).map(|p| p[0].v);
    extrapolated_over(w, lo, hi, counter, per_sec, resets)
}

/// `extrapolated`, given the value before each counter reset in `w`, in order.
fn extrapolated_over(w: &[Sample], lo: i64, hi: i64, counter: bool, per_sec: bool, resets: impl Iterator<Item = f64>) -> Option<f64> {
    if w.len() < 2 {
        return None;
    }
    let (first, last) = (w[0], w[w.len() - 1]);
    let mut result = last.v - first.v;
    for prev in resets {
        result += prev;
    }
    let sampled = (last.t - first.t) as f64 / 1000.0;
    let avg = sampled / (w.len() - 1) as f64;
    let threshold = avg * 1.1;
    let mut to_start = (first.t - lo) as f64 / 1000.0;
    let mut to_end = (hi - last.t) as f64 / 1000.0;
    if to_start >= threshold {
        to_start = avg / 2.0;
    }
    if counter && result > 0.0 && first.v >= 0.0 {
        to_start = to_start.min(sampled * (first.v / result));
    }
    if to_end >= threshold {
        to_end = avg / 2.0;
    }
    let mut factor = (sampled + to_start + to_end) / sampled;
    if per_sec {
        factor /= (hi - lo) as f64 / 1000.0;
    }
    Some(result * factor)
}

fn range_fn(f: Func, w: &[Sample], lo: i64, hi: i64) -> Option<f64> {
    let n = w.len();
    if n == 0 {
        return None;
    }
    let vals = || w.iter().map(|s| s.v);
    let mean = || vals().sum::<f64>() / n as f64;
    Some(match f {
        Func::Rate => extrapolated(w, lo, hi, true, true)?,
        Func::Increase => extrapolated(w, lo, hi, true, false)?,
        Func::Delta => extrapolated(w, lo, hi, false, false)?,
        Func::Irate | Func::Idelta => {
            let (p, l) = (w.get(n.checked_sub(2)?)?, w[n - 1]);
            let dt = (l.t - p.t) as f64 / 1000.0;
            match f {
                Func::Idelta => l.v - p.v,
                _ if dt <= 0.0 => return None,
                _ if l.v < p.v => l.v / dt,
                _ => (l.v - p.v) / dt,
            }
        }
        Func::Deriv => stats::linear_regression(w, w[0].t)?.0,
        Func::AvgOT => mean(),
        Func::SumOT => vals().sum(),
        Func::CountOT => n as f64,
        Func::LastOT => w[n - 1].v,
        Func::MinOT => vals().fold(f64::NAN, |m, x| if m > x || m.is_nan() { x } else { m }),
        Func::MaxOT => vals().fold(f64::NAN, |m, x| if m < x || m.is_nan() { x } else { m }),
        Func::StdvarOT | Func::StddevOT => {
            let (_, var) = stats::mean_and_var(vals());
            if f == Func::StddevOT { var.sqrt() } else { var }
        }
        Func::MadOT => {
            let v: Vec<f64> = vals().collect();
            stats::mad(&v)
        }
        Func::MedianOT => {
            let v: Vec<f64> = vals().collect();
            stats::quantile(0.5, &v)
        }
        Func::ZscoreOT => stats::zscore_over_time(w)?,
        Func::Changes => stats::changes(w)?,
        Func::Resets => stats::resets(w)?,
        _ => unreachable!("not a single-argument range function"),
    })
}

/// Prometheus `bucketQuantile` over `(upper bound, cumulative count)` pairs.
fn bucket_quantile(q: f64, mut b: Vec<(f64, f64)>) -> f64 {
    if q.is_nan() {
        return f64::NAN;
    }
    if q < 0.0 {
        return f64::NEG_INFINITY;
    }
    if q > 1.0 {
        return f64::INFINITY;
    }
    b.sort_by(|x, y| x.0.total_cmp(&y.0));
    if b.last().is_none_or(|x| x.0 != f64::INFINITY) {
        return f64::NAN;
    }
    b.dedup_by(|cur, prev| {
        let same = cur.0 == prev.0;
        if same {
            prev.1 += cur.1;
        }
        same
    });
    if b.len() < 2 {
        return f64::NAN;
    }
    for i in 1..b.len() {
        b[i].1 = b[i].1.max(b[i - 1].1);
    }
    let obs = b[b.len() - 1].1;
    if obs == 0.0 {
        return f64::NAN;
    }
    let mut rank = q * obs;
    let i = b.partition_point(|x| x.1 < rank);
    if i >= b.len() - 1 {
        return b[b.len() - 2].0;
    }
    if i == 0 && b[0].0 <= 0.0 {
        return b[0].0;
    }
    let (start, mut count) = (if i > 0 { b[i - 1].0 } else { 0.0 }, b[i].1);
    if i > 0 {
        count -= b[i - 1].1;
        rank -= b[i - 1].1;
    }
    start + (b[i].0 - start) * (rank / count)
}

/// Go `regexp.Expand` subset: `$1`, `${1}`, `$name`, `${name}`, `$$`.
fn expand(repl: &str, re: &Regex, caps: &[Option<String>]) -> String {
    let (mut out, c): (String, Vec<char>) = (String::new(), repl.chars().collect());
    let mut i = 0;
    while i < c.len() {
        if c[i] != '$' || i + 1 == c.len() {
            out.push(c[i]);
            i += 1;
            continue;
        }
        if c[i + 1] == '$' {
            out.push('$');
            i += 2;
            continue;
        }
        let (name, next): (String, usize) = if c[i + 1] == '{' {
            match c[i + 2..].iter().position(|&x| x == '}') {
                Some(p) => (c[i + 2..i + 2 + p].iter().collect(), i + 3 + p),
                None => {
                    out.push('$');
                    i += 1;
                    continue;
                }
            }
        } else {
            let e = c[i + 1..].iter().position(|x| !(x.is_alphanumeric() || *x == '_')).map_or(c.len(), |p| i + 1 + p);
            (c[i + 1..e].iter().collect(), e)
        };
        if name.is_empty() {
            out.push('$');
            i += 1;
            continue;
        }
        let idx = name.parse::<usize>().ok().or_else(|| re.names.iter().position(|n| n.as_deref() == Some(name.as_str())));
        if let Some(Some(v)) = idx.and_then(|g| caps.get(g)) {
            out.push_str(v);
        }
        i = next;
    }
    out
}

fn window(samples: &[Sample], lo: i64, hi: i64) -> &[Sample] {
    let a = samples.partition_point(|x| x.t <= lo);
    let b = samples.partition_point(|x| x.t <= hi);
    &samples[a..b.max(a)]
}

const MATRIX_HEAD: &str = "{\"status\":\"success\",\"data\":{\"resultType\":\"matrix\",\"result\":[";

struct RangeTransformData {
    start: i64,
    step: i64,
    steps: Vec<Vec<Elem>>,
}

struct Eval<'a> {
    q: &'a Query,
    data: Vec<Vec<SeriesData>>,
    subqueries: Vec<Vec<SeriesData>>,
    range_transforms: Vec<RangeTransformData>,
    memory: QueryMemory,
    _workspace: Option<Reservation>,
}

impl Eval<'_> {
    /// Reads each selector once for `[start - lookback/range - offset, end - offset]`.
    #[cfg(test)]
    fn fetch<'q>(store: &MetricsStore, tenant: &str, q: &'q Query, start: i64, end: i64) -> Result<Eval<'q>, String> {
        Self::fetch_accounted(store, tenant, q, start, end, &store.query_memory())
    }

    fn fetch_accounted<'q>(store: &MetricsStore, tenant: &str, q: &'q Query, start: i64, end: i64, memory: &QueryMemory) -> Result<Eval<'q>, String> {
        Self::fetch_step_accounted(store, tenant, q, start, end, DEFAULT_STEP_MS, memory)
    }

    fn fetch_step_accounted<'q>(
        store: &MetricsStore, tenant: &str, q: &'q Query, start: i64, end: i64, step: i64, memory: &QueryMemory,
    ) -> Result<Eval<'q>, String> {
        memory.charge(q.sels.len().saturating_mul(256))?;
        let plan = q.plan(start, end, step);
        let mut data = Vec::with_capacity(q.sels.len());
        for (id, s) in q.sels.iter().enumerate() {
            let bound = plan.sels[id];
            let (lo, hi) = (bound.lo, bound.hi);
            let pre = &s.matchers;
            let projection = match &q.expr {
                Expr::Agg {
                    op: AggOp::Sum | AggOp::Avg | AggOp::Min | AggOp::Max | AggOp::Count
                        | AggOp::Stddev | AggOp::Stdvar | AggOp::Median,
                    param: None, without, labels, expr,
                } if s.range.is_none()
                    && matches!(expr.as_ref(), Expr::Sel(selected) if *selected == id) => Some((*without, labels)),
                _ => None,
            };
            let mut v = if bound.latest {
                if let Some((without, by)) = projection {
                    store.select_latest_projected_accounted(tenant, lo, hi, pre, &|name| {
                        if without { name != "__name__" && !by.iter().any(|n| n == name) } else { by.iter().any(|n| n == name) }
                    }, memory)?
                } else { store.select_latest_accounted(tenant, lo, hi, pre, memory)? }
            } else if let Some((without, by)) = projection {
                match store.try_select_projected_accounted(tenant, lo, hi, pre, &|name| {
                    if without { name != "__name__" && !by.iter().any(|n| n == name) } else { by.iter().any(|n| n == name) }
                }, memory)? {
                    Some(rows) => rows,
                    None => store.select_accounted(tenant, lo, hi, pre, memory)?,
                }
            } else { store.select_accounted(tenant, lo, hi, pre, memory)? };
            if s.range.is_some() {
                for sd in &mut v {
                    sd.samples.retain(|x| x.v.to_bits() != STALE_NAN_BITS);
                }
                v.retain(|sd| !sd.samples.is_empty());
            }
            data.push(v);
        }
        let mut ev = Eval {
            q,
            data,
            subqueries: (0..q.subqueries).map(|_| Vec::new()).collect(),
            range_transforms: (0..q.range_transforms)
                .map(|_| RangeTransformData { start: 0, step: 1, steps: Vec::new() })
                .collect(),
            memory: memory.clone(),
            _workspace: None,
        };
        if q.subqueries > 0 || q.range_transforms > 0 {
            ev.prepare_derived(&q.expr, &plan)?;
        }
        Ok(ev)
    }

    /// Post-order evaluation of subqueries and range transforms so every inner timestamp is
    /// evaluated once and `eval` stays purely read-only.
    fn prepare_derived(&mut self, e: &Expr, plan: &QueryPlan) -> Result<(), String> {
        match e {
            Expr::Num(_) | Expr::Str(_) | Expr::Sel(_) => return Ok(()),
            Expr::Offset { expr, .. } | Expr::Neg(expr) | Expr::LabelReplace { expr, .. } => {
                self.prepare_derived(expr, plan)?;
            }
            Expr::Bin { lhs, rhs, .. } => {
                self.prepare_derived(lhs, plan)?;
                self.prepare_derived(rhs, plan)?;
            }
            Expr::Agg { param, expr, .. } => {
                if let Some(p) = param { self.prepare_derived(p, plan)?; }
                self.prepare_derived(expr, plan)?;
            }
            Expr::QuantilesAgg { phis, expr, .. } | Expr::QuantilesOT { phis, expr, .. } => {
                for p in phis { self.prepare_derived(p, plan)?; }
                self.prepare_derived(expr, plan)?;
            }
            Expr::Call(_, args) => {
                for a in args { self.prepare_derived(a, plan)?; }
            }
            Expr::Subquery { id, expr, range, .. } => {
                self.prepare_derived(expr, plan)?;
                let grid = plan.subqueries[*id];
                let eff_step = grid.step.max(1);
                if *range as i128 / eff_step as i128 > MAX_POINTS as i128 {
                    return Err("exceeded maximum resolution of 11,000 points per subquery".into());
                }
                let (first, last) = aligned_subquery_span(grid.start as i128 - *range as i128, grid.end as i128, eff_step);
                let mut by_key: BTreeMap<String, SeriesData> = BTreeMap::new();
                if first <= last {
                    let count = (last - first) / eff_step as i128 + 1;
                    if count > (MAX_POINTS as i128) * 4 {
                        return Err("exceeded maximum resolution of subquery points across query range".into());
                    }
                    let mut ts_128 = first;
                    while ts_128 <= last {
                        if let Ok(ts) = i64::try_from(ts_128) {
                            let elems = match self.eval(expr, ts)? {
                                Value::Scalar(v) => vec![Elem { labels: Vec::new(), v }],
                                Value::Vector(vs) => vs,
                            };
                            self.memory.charge(elems.len().saturating_mul(32))?;
                            for el in elems {
                                if el.v.to_bits() == STALE_NAN_BITS {
                                    continue;
                                }
                                let key = labels_key(&el.labels);
                                if !by_key.contains_key(&key) {
                                    self.memory.charge(256usize.saturating_add(crate::metrics::labels_memory(&el.labels).saturating_mul(2)))?;
                                }
                                let sd = by_key.entry(key).or_insert_with(|| SeriesData { labels: el.labels, samples: Vec::new() });
                                if sd.samples.last().is_some_and(|p| p.t == ts) {
                                    return Err("vector cannot contain metrics with the same labelset".into());
                                }
                                sd.samples.push(Sample { t: ts, v: el.v });
                            }
                        }
                        ts_128 += eff_step as i128;
                    }
                }
                self.subqueries[*id] = by_key.into_values().collect();
            }
            Expr::RangeTransform { id, op, param, expr } => {
                if let Some(p) = param { self.prepare_derived(p, plan)?; }
                self.prepare_derived(expr, plan)?;
                let grid = plan.range_transforms[*id];
                let step = grid.step.max(1);
                let n_steps = if grid.start <= grid.end {
                    let count = (grid.end as i128 - grid.start as i128) / step as i128 + 1;
                    if count > (MAX_POINTS as i128) * 4 {
                        return Err("exceeded maximum resolution of range transform points".into());
                    }
                    count as usize
                } else {
                    0
                };
                let p_val = param.as_deref().map(|p| self.scalar(p, grid.start)).transpose()?;
                if *op == RangeOp::SmoothExponential {
                    let sf = p_val.unwrap_or(f64::NAN);
                    if !(sf > 0.0 && sf <= 1.0) {
                        return Err(format!("invalid smoothing factor {sf}: expected 0 < sf <= 1"));
                    }
                }
                let mut per_series: BTreeMap<String, (Labels, Vec<(usize, f64)>)> = BTreeMap::new();
                let mut t = grid.start;
                for idx in 0..n_steps {
                    let elems = self.vector(expr, t)?;
                    self.memory.charge(elems.len().saturating_mul(32))?;
                    for el in elems {
                        let key = labels_key(&el.labels);
                        if !per_series.contains_key(&key) {
                            self.memory.charge(256usize.saturating_add(crate::metrics::labels_memory(&el.labels).saturating_mul(2)))?;
                        }
                        let entry = per_series.entry(key).or_insert_with(|| (el.labels, Vec::new()));
                        if entry.1.last().is_some_and(|p| p.0 == idx) {
                            return Err("vector cannot contain metrics with the same labelset".into());
                        }
                        entry.1.push((idx, el.v));
                    }
                    let Some(next) = t.checked_add(step) else { break };
                    t = next;
                }
                let mut steps: Vec<Vec<Elem>> = vec![Vec::new(); n_steps];
                for (_, (labels, pts)) in per_series {
                    let out_labels = drop_name(labels);
                    let transformed = stats::apply_range_transform(*op, p_val, &pts)?;
                    self.memory.charge(transformed.len().saturating_mul(32))?;
                    for (idx, v) in transformed {
                        steps[idx].push(Elem { labels: out_labels.clone(), v });
                    }
                }
                self.range_transforms[*id] = RangeTransformData { start: grid.start, step, steps };
            }
        }
        Ok(())
    }

    /// General evaluation copies labels and samples per step; selector windows and streamed
    /// aggregates read the fetched series in place and charge their own output.
    fn with_workspace(mut self) -> Result<Self, String> {
        let geometry = self.data.iter().flatten().fold(4096usize, |bytes, series| bytes
            .saturating_add(512).saturating_add(crate::metrics::labels_memory(&series.labels).saturating_mul(8))
            .saturating_add(series.samples.len().saturating_mul(16)));
        self._workspace = Some(self.memory.reserve(geometry.saturating_mul(self.q.expr.workspace_units()))?);
        Ok(self)
    }

    fn instant(&self, id: usize, t: i64) -> Vec<Elem> {
        let ts = t - self.q.sels[id].offset;
        self.data[id].iter()
            .filter_map(|sd| Some(Elem { v: instant_value(&sd.samples, ts)?, labels: sd.labels.clone() }))
            .collect()
    }

    /// Per-series sample slices in the left-open window `(t - offset - range, t - offset]`.
    fn windows(&self, id: usize, t: i64) -> (i64, i64, impl Iterator<Item = (&Labels, &[Sample])>) {
        let s = &self.q.sels[id];
        let hi = t - s.offset;
        let lo = hi - s.range.unwrap_or(LOOKBACK_MS);
        let it = self.data[id].iter().filter_map(move |sd| {
            let w = window(&sd.samples, lo, hi);
            (!w.is_empty()).then_some((&sd.labels, w))
        });
        (lo, hi, it)
    }

    /// Resolves any matrix expression (range selector, subquery, or offset matrix) to `(lo, hi, series)`.
    fn matrix_series<'a>(&'a self, e: &Expr, t: i64) -> Result<(i64, i64, &'a [SeriesData]), String> {
        match e {
            Expr::Sel(id) => {
                let s = &self.q.sels[*id];
                let hi = t.saturating_sub(s.offset);
                let lo = hi.saturating_sub(s.range.unwrap_or(LOOKBACK_MS));
                Ok((lo, hi, &self.data[*id]))
            }
            Expr::Subquery { id, range, .. } => {
                let hi = t;
                let lo = hi.saturating_sub(*range);
                Ok((lo, hi, &self.subqueries[*id]))
            }
            Expr::Offset { expr, offset } => self.matrix_series(expr, t.saturating_sub(*offset)),
            _ => Err("expected a range vector".into()),
        }
    }

    fn scalar(&self, e: &Expr, t: i64) -> Result<f64, String> {
        match self.eval(e, t)? {
            Value::Scalar(v) => Ok(v),
            Value::Vector(_) => Err("expected a scalar".into()),
        }
    }

    fn vector(&self, e: &Expr, t: i64) -> Result<Vec<Elem>, String> {
        match self.eval(e, t)? {
            Value::Vector(v) => Ok(v),
            Value::Scalar(_) => Err("expected an instant vector".into()),
        }
    }

    fn eval(&self, e: &Expr, t: i64) -> Result<Value, String> {
        Ok(match e {
            Expr::Num(v) => Value::Scalar(*v),
            Expr::Str(_) => return Err("a string literal is not allowed here".into()),
            Expr::Sel(id) => Value::Vector(self.instant(*id, t)),
            Expr::Subquery { .. } => return Err("subquery evaluates to a range vector".into()),
            Expr::Offset { expr, offset } => self.eval(expr, t.saturating_sub(*offset))?,
            Expr::Neg(x) => match self.eval(x, t)? {
                Value::Scalar(v) => Value::Scalar(-v),
                Value::Vector(vs) => {
                    Value::Vector(vs.into_iter().map(|e| Elem { labels: drop_name(e.labels), v: -e.v }).collect())
                }
            },
            Expr::Bin { op, ret_bool, matching, lhs, rhs } => {
                self.binary(*op, *ret_bool, matching.as_ref(), self.eval(lhs, t)?, self.eval(rhs, t)?)?
            }
            Expr::Agg { op, param, without, labels, expr } => {
                let k = param.as_deref().map(|p| self.scalar(p, t)).transpose()?;
                Value::Vector(aggregate(*op, k, *without, labels, self.vector(expr, t)?))
            }
            Expr::QuantilesAgg { label, phis, without, labels, expr } => {
                let ps: Vec<f64> = phis.iter().map(|p| self.scalar(p, t)).collect::<Result<_, _>>()?;
                Value::Vector(aggregate_quantiles(label, &ps, *without, labels, self.vector(expr, t)?))
            }
            Expr::QuantilesOT { label, phis, expr } => {
                let ps: Vec<f64> = phis.iter().map(|p| self.scalar(p, t)).collect::<Result<_, _>>()?;
                let (lo, hi, series) = self.matrix_series(expr, t)?;
                let mut out = Vec::new();
                for sd in series {
                    let w = window(&sd.samples, lo, hi);
                    if w.is_empty() {
                        continue;
                    }
                    let mut vals: Vec<f64> = w.iter().map(|s| s.v).filter(|v| !v.is_nan()).collect();
                    vals.sort_by(f64::total_cmp);
                    let base = drop_name(sd.labels.clone());
                    for &phi in &ps {
                        let v = stats::quantile_sorted(phi, &vals);
                        out.push(Elem { labels: set_label(base.clone(), label, format_val_label(phi)), v });
                    }
                }
                Value::Vector(out)
            }
            Expr::RangeTransform { id, .. } => {
                let rt = &self.range_transforms[*id];
                let diff = t as i128 - rt.start as i128;
                let step = rt.step.max(1) as i128;
                if diff >= 0 && diff % step == 0 {
                    let idx = (diff / step) as usize;
                    Value::Vector(rt.steps.get(idx).cloned().unwrap_or_default())
                } else {
                    Value::Vector(Vec::new())
                }
            }
            Expr::Call(f, args) => self.call(*f, args, t)?,
            Expr::LabelReplace { expr, dst, repl, src, re } => {
                let mut vs = self.vector(expr, t)?;
                for e in &mut vs {
                    if let Some(caps) = re.captures(label(&e.labels, src)) {
                        let val = expand(repl, re, &caps);
                        e.labels.retain(|(k, _)| k != dst);
                        if !val.is_empty() {
                            e.labels.push((dst.clone(), val));
                            e.labels.sort();
                        }
                    }
                }
                Value::Vector(vs)
            }
        })
    }

    fn binary(&self, op: BinOp, ret_bool: bool, matching: Option<&VectorMatching>, l: Value, r: Value) -> Result<Value, String> {
        // Filtering comparisons keep the vector side's sample (and name); everything else drops the name.
        let combine = |out: &mut Vec<Elem>, e: Elem, a: f64, b: f64| {
            let (v, keep) = op.apply(a, b);
            if !op.is_cmp() {
                out.push(Elem { labels: drop_name(e.labels), v });
            } else if ret_bool {
                out.push(Elem { labels: drop_name(e.labels), v: if keep { 1.0 } else { 0.0 } });
            } else if keep {
                out.push(e);
            }
        };
        let mut out = Vec::new();
        match (l, r) {
            (Value::Scalar(a), Value::Scalar(b)) => {
                let (v, keep) = op.apply(a, b);
                return Ok(Value::Scalar(if op.is_cmp() { if keep { 1.0 } else { 0.0 } } else { v }));
            }
            (Value::Vector(vs), Value::Scalar(s)) => vs.into_iter().for_each(|e| {
                let a = e.v;
                combine(&mut out, e, a, s)
            }),
            (Value::Scalar(s), Value::Vector(vs)) => vs.into_iter().for_each(|e| {
                let b = e.v;
                combine(&mut out, e, s, b)
            }),
            (Value::Vector(ls), Value::Vector(rs)) => {
                let sig = |labels: &Labels| match_key(labels, matching);
                if op.is_set() {
                    match op {
                        BinOp::And => {
                            let right_keys: HashSet<String> = rs.iter().map(|e| sig(&e.labels)).collect();
                            for e in ls {
                                if right_keys.contains(&sig(&e.labels)) {
                                    out.push(e);
                                }
                            }
                        }
                        BinOp::Unless => {
                            let right_keys: HashSet<String> = rs.iter().map(|e| sig(&e.labels)).collect();
                            for e in ls {
                                if !right_keys.contains(&sig(&e.labels)) {
                                    out.push(e);
                                }
                            }
                        }
                        BinOp::Or => {
                            let left_keys: HashSet<String> = ls.iter().map(|e| sig(&e.labels)).collect();
                            out.extend(ls);
                            for e in rs {
                                if !left_keys.contains(&sig(&e.labels)) {
                                    out.push(e);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    return Ok(Value::Vector(out));
                }
                let card = matching.map_or(&GroupCard::OneToOne, |m| &m.card);
                let keep_name = op.is_cmp() && !ret_bool;
                match card {
                    GroupCard::OneToOne => {
                        let mut right = HashMap::with_capacity(rs.len());
                        for e in &rs {
                            if right.insert(sig(&e.labels), e.v).is_some() {
                                return Err("many-to-many matching not allowed: matching labels must be unique on one side".into());
                            }
                        }
                        let mut seen = HashSet::new();
                        for e in ls {
                            let k = sig(&e.labels);
                            let Some(&b) = right.get(&k) else { continue };
                            if !seen.insert(k) {
                                return Err("multiple matches for labels: many-to-one matching must be explicit (group_left/group_right)".into());
                            }
                            let a = e.v;
                            let (v, keep) = op.apply(a, b);
                            if !op.is_cmp() || ret_bool || keep {
                                let labels = one_to_one_labels(e.labels, matching, keep_name);
                                let val = if op.is_cmp() && ret_bool { if keep { 1.0 } else { 0.0 } } else { v };
                                out.push(Elem { labels, v: val });
                            }
                        }
                    }
                    GroupCard::ManyToOne(include) => {
                        let mut right = HashMap::with_capacity(rs.len());
                        for e in rs {
                            if right.insert(sig(&e.labels), e).is_some() {
                                return Err("found duplicate series for the match group on the right hand-side of the operation".into());
                            }
                        }
                        for e in ls {
                            let k = sig(&e.labels);
                            let Some(r) = right.get(&k) else { continue };
                            let (v, keep) = op.apply(e.v, r.v);
                            if !op.is_cmp() || ret_bool || keep {
                                let labels = merge_included(e.labels, &r.labels, include, keep_name);
                                let val = if op.is_cmp() && ret_bool { if keep { 1.0 } else { 0.0 } } else { v };
                                out.push(Elem { labels, v: val });
                            }
                        }
                    }
                    GroupCard::OneToMany(include) => {
                        let mut left = HashMap::with_capacity(ls.len());
                        for e in ls {
                            if left.insert(sig(&e.labels), e).is_some() {
                                return Err("found duplicate series for the match group on the left hand-side of the operation".into());
                            }
                        }
                        for r in rs {
                            let k = sig(&r.labels);
                            let Some(l) = left.get(&k) else { continue };
                            let (v, keep) = op.apply(l.v, r.v);
                            if !op.is_cmp() || ret_bool || keep {
                                let labels = merge_included(r.labels, &l.labels, include, keep_name);
                                let val = if op.is_cmp() && ret_bool { if keep { 1.0 } else { 0.0 } } else { v };
                                out.push(Elem { labels, v: val });
                            }
                        }
                    }
                }
            }
        }
        Ok(Value::Vector(out))
    }

    fn call(&self, f: Func, args: &[Expr], t: i64) -> Result<Value, String> {
        let arg = |k: usize| self.scalar(&args[k], t);
        match f {
            Func::Rate
            | Func::Increase
            | Func::Irate
            | Func::Delta
            | Func::Idelta
            | Func::Deriv
            | Func::AvgOT
            | Func::SumOT
            | Func::MinOT
            | Func::MaxOT
            | Func::CountOT
            | Func::LastOT
            | Func::StddevOT
            | Func::StdvarOT
            | Func::MadOT
            | Func::MedianOT
            | Func::ZscoreOT
            | Func::Changes
            | Func::Resets => {
                let (lo, hi, series) = self.matrix_series(&args[0], t)?;
                let out = series
                    .iter()
                    .filter_map(|sd| {
                        let w = window(&sd.samples, lo, hi);
                        if w.is_empty() {
                            return None;
                        }
                        let v = range_fn(f, w, lo, hi)?;
                        let labels = if f == Func::LastOT { sd.labels.clone() } else { drop_name(sd.labels.clone()) };
                        Some(Elem { labels, v })
                    })
                    .collect();
                return Ok(Value::Vector(out));
            }
            Func::QuantileOT => {
                let phi = arg(0)?;
                let (lo, hi, series) = self.matrix_series(&args[1], t)?;
                let out = series
                    .iter()
                    .filter_map(|sd| {
                        let w = window(&sd.samples, lo, hi);
                        if w.is_empty() {
                            return None;
                        }
                        let vals: Vec<f64> = w.iter().map(|s| s.v).collect();
                        Some(Elem { labels: drop_name(sd.labels.clone()), v: stats::quantile(phi, &vals) })
                    })
                    .collect();
                return Ok(Value::Vector(out));
            }
            Func::PredictLinear => {
                let (lo, hi, series) = self.matrix_series(&args[0], t)?;
                let horizon = arg(1)?;
                let out = series
                    .iter()
                    .filter_map(|sd| {
                        let w = window(&sd.samples, lo, hi);
                        let (slope, intercept) = stats::linear_regression(w, hi)?;
                        Some(Elem { labels: drop_name(sd.labels.clone()), v: intercept + slope * horizon })
                    })
                    .collect();
                return Ok(Value::Vector(out));
            }
            Func::DoubleExpSmooth => {
                let (lo, hi, series) = self.matrix_series(&args[0], t)?;
                let (sf, tf) = (arg(1)?, arg(2)?);
                if !(sf > 0.0 && sf < 1.0) {
                    return Err(format!("invalid smoothing factor {sf}: expected 0 < sf < 1"));
                }
                if !(tf > 0.0 && tf < 1.0) {
                    return Err(format!("invalid trend factor {tf}: expected 0 < tf < 1"));
                }
                let mut out = Vec::new();
                for sd in series {
                    let w = window(&sd.samples, lo, hi);
                    if let Some(v) = stats::double_exponential_smoothing(w, sf, tf)? {
                        out.push(Elem { labels: drop_name(sd.labels.clone()), v });
                    }
                }
                return Ok(Value::Vector(out));
            }
            Func::ShareGtOT | Func::ShareLeOT => {
                let (lo, hi, series) = self.matrix_series(&args[0], t)?;
                let limit = arg(1)?;
                let gt = f == Func::ShareGtOT;
                let out = series
                    .iter()
                    .filter_map(|sd| {
                        let w = window(&sd.samples, lo, hi);
                        let v = stats::share_cmp(w, limit, gt)?;
                        Some(Elem { labels: drop_name(sd.labels.clone()), v })
                    })
                    .collect();
                return Ok(Value::Vector(out));
            }
            _ => {}
        }
        let map = |vs: Vec<Elem>, g: &dyn Fn(f64) -> f64| {
            Value::Vector(vs.into_iter().map(|e| Elem { labels: drop_name(e.labels), v: g(e.v) }).collect())
        };
        Ok(match f {
            Func::Time => Value::Scalar(t as f64 / 1000.0),
            Func::Vector => Value::Vector(vec![Elem { labels: Vec::new(), v: arg(0)? }]),
            Func::Scalar => {
                let vs = self.vector(&args[0], t)?;
                Value::Scalar(if vs.len() == 1 { vs[0].v } else { f64::NAN })
            }
            Func::Absent => {
                if !self.vector(&args[0], t)?.is_empty() {
                    return Ok(Value::Vector(Vec::new()));
                }
                let mut labels: Labels = match &args[0] {
                    Expr::Sel(id) => self.q.sels[*id]
                        .matchers
                        .iter()
                        .filter(|m| m.op == MatchOp::Eq && m.name != "__name__")
                        .map(|m| (m.name.clone(), m.value.clone()))
                        .collect(),
                    _ => Vec::new(),
                };
                labels.sort();
                labels.dedup_by(|a, b| a.0 == b.0);
                Value::Vector(vec![Elem { labels, v: 1.0 }])
            }
            Func::HistogramQuantile => {
                let q = arg(0)?;
                let mut groups: BTreeMap<String, (Labels, Vec<(f64, f64)>)> = BTreeMap::new();
                for e in self.vector(&args[1], t)? {
                    let Ok(ub) = label(&e.labels, "le").parse::<f64>() else { continue };
                    let mut l = drop_name(e.labels);
                    l.retain(|(k, _)| k != "le");
                    groups.entry(labels_key(&l)).or_insert_with(|| (l, Vec::new())).1.push((ub, e.v));
                }
                Value::Vector(groups.into_values().map(|(labels, b)| Elem { labels, v: bucket_quantile(q, b) }).collect())
            }
            Func::Sort | Func::SortDesc => {
                let mut vs = self.vector(&args[0], t)?;
                let desc = f == Func::SortDesc;
                vs.sort_by(|a, b| match (a.v.is_nan(), b.v.is_nan()) {
                    (false, false) if desc => b.v.total_cmp(&a.v),
                    (false, false) => a.v.total_cmp(&b.v),
                    (x, y) => x.cmp(&y),
                });
                Value::Vector(vs)
            }
            Func::Round => {
                let to = if args.len() > 1 { arg(1)? } else { 1.0 };
                let inv = 1.0 / to;
                map(self.vector(&args[0], t)?, &|v| (v * inv + 0.5).floor() / inv)
            }
            Func::ClampMin => {
                let lo = arg(1)?;
                map(self.vector(&args[0], t)?, &|v| go_max(lo, v))
            }
            Func::ClampMax => {
                let hi = arg(1)?;
                map(self.vector(&args[0], t)?, &|v| go_min(hi, v))
            }
            Func::Clamp => {
                let (lo, hi) = (arg(1)?, arg(2)?);
                if hi < lo {
                    return Ok(Value::Vector(Vec::new()));
                }
                map(self.vector(&args[0], t)?, &|v| go_max(lo, go_min(hi, v)))
            }
            _ => {
                let g: fn(f64) -> f64 = match f {
                    Func::Abs => f64::abs,
                    Func::Ceil => f64::ceil,
                    Func::Floor => f64::floor,
                    Func::Exp => f64::exp,
                    Func::Ln => f64::ln,
                    Func::Log2 => f64::log2,
                    Func::Log10 => f64::log10,
                    Func::Sqrt => f64::sqrt,
                    Func::Sgn => |v: f64| if v > 0.0 { 1.0 } else if v < 0.0 { -1.0 } else { v },
                    _ => unreachable!("handled above"),
                };
                map(self.vector(&args[0], t)?, &g)
            }
        })
    }
}

fn match_key(labels: &Labels, matching: Option<&VectorMatching>) -> String {
    let filtered: Labels = match matching {
        None => labels.iter().filter(|(k, _)| k != "__name__").cloned().collect(),
        Some(m) if m.on => labels.iter().filter(|(k, _)| m.labels.contains(k)).cloned().collect(),
        Some(m) => labels.iter().filter(|(k, _)| k != "__name__" && !m.labels.contains(k)).cloned().collect(),
    };
    labels_key(&filtered)
}

fn one_to_one_labels(mut labels: Labels, matching: Option<&VectorMatching>, keep_name: bool) -> Labels {
    if !keep_name {
        labels.retain(|(k, _)| k != "__name__");
    }
    if let Some(m) = matching {
        if m.on {
            labels.retain(|(k, _)| m.labels.contains(k));
        } else {
            labels.retain(|(k, _)| !m.labels.contains(k));
        }
    }
    labels
}

fn merge_included(mut base: Labels, donor: &Labels, include: &[String], keep_name: bool) -> Labels {
    if !keep_name {
        base.retain(|(k, _)| k != "__name__");
    }
    for inc in include {
        base.retain(|(k, _)| k != inc);
        if let Some((_, v)) = donor.iter().find(|(k, _)| k == inc) {
            if !v.is_empty() {
                base.push((inc.clone(), v.clone()));
            }
        }
    }
    base.sort();
    base
}

fn set_label(mut labels: Labels, name: &str, value: String) -> Labels {
    labels.retain(|(k, _)| k != name);
    if !value.is_empty() {
        labels.push((name.to_string(), value));
        labels.sort();
    }
    labels
}

fn format_val_label(v: f64) -> String {
    let mut s = String::new();
    push_val(&mut s, v);
    s
}

fn aggregate_quantiles(label_name: &str, phis: &[f64], without: bool, by: &[String], vs: Vec<Elem>) -> Vec<Elem> {
    let mut groups: BTreeMap<String, (Labels, Vec<f64>)> = BTreeMap::new();
    for e in vs {
        let g: Labels = e
            .labels
            .iter()
            .filter(|(n, _)| if without { n != "__name__" && !by.contains(n) } else { by.contains(n) })
            .cloned()
            .collect();
        groups.entry(labels_key(&g)).or_insert_with(|| (g, Vec::new())).1.push(e.v);
    }
    let mut out = Vec::new();
    for (_, (labels, raw)) in groups {
        let mut vals: Vec<f64> = raw.into_iter().filter(|v| !v.is_nan()).collect();
        vals.sort_by(f64::total_cmp);
        for &phi in phis {
            let v = stats::quantile_sorted(phi, &vals);
            out.push(Elem { labels: set_label(labels.clone(), label_name, format_val_label(phi)), v });
        }
    }
    out
}

fn aggregate(op: AggOp, k: Option<f64>, without: bool, by: &[String], vs: Vec<Elem>) -> Vec<Elem> {
    let mut groups: BTreeMap<String, (Labels, Vec<Elem>)> = BTreeMap::new();
    for e in vs {
        let g: Labels = e
            .labels
            .iter()
            .filter(|(n, _)| if without { n != "__name__" && !by.contains(n) } else { by.contains(n) })
            .cloned()
            .collect();
        groups.entry(labels_key(&g)).or_insert_with(|| (g, Vec::new())).1.push(e);
    }
    let mut out = Vec::new();
    for (_, (labels, mut es)) in groups {
        match op {
            AggOp::Topk | AggOp::Bottomk => {
                let k = k.unwrap_or(0.0);
                if !(k >= 1.0) {
                    continue;
                }
                let top = op == AggOp::Topk;
                // NaN ranks last for both directions, as in Prometheus.
                es.sort_by(|a, b| match (a.v.is_nan(), b.v.is_nan()) {
                    (false, false) if top => b.v.total_cmp(&a.v),
                    (false, false) => a.v.total_cmp(&b.v),
                    (x, y) => x.cmp(&y),
                });
                es.truncate(k.min(es.len() as f64) as usize);
                out.extend(es);
                continue;
            }
            AggOp::Zscore => {
                let (mean, var) = stats::mean_and_var(es.iter().map(|e| e.v));
                let sd = var.sqrt();
                for e in es {
                    let v = if sd == 0.0 {
                        if e.v.is_nan() { f64::NAN } else { 0.0 }
                    } else {
                        (e.v - mean) / sd
                    };
                    out.push(Elem { labels: drop_name(e.labels), v });
                }
                continue;
            }
            AggOp::OutliersMad => {
                let tol = k.unwrap_or(f64::NAN);
                if !(tol >= 0.0) {
                    continue;
                }
                let raw: Vec<f64> = es.iter().map(|e| e.v).collect();
                let (med, mad) = stats::median_and_mad(&raw);
                if !med.is_finite() || !mad.is_finite() {
                    continue;
                }
                let thresh = tol * mad;
                for e in es {
                    if !e.v.is_nan() && (e.v - med).abs() > thresh {
                        out.push(e);
                    }
                }
                continue;
            }
            AggOp::OutliersIqr => {
                let tol = k.unwrap_or(f64::NAN);
                if !(tol >= 0.0) {
                    continue;
                }
                let raw: Vec<f64> = es.iter().map(|e| e.v).collect();
                let (q25, q75) = stats::quartiles(&raw);
                if !q25.is_finite() || !q75.is_finite() {
                    continue;
                }
                let iqr = q75 - q25;
                let lo = q25 - tol * iqr;
                let hi = q75 + tol * iqr;
                for e in es {
                    if !e.v.is_nan() && (e.v < lo || e.v > hi) {
                        out.push(e);
                    }
                }
                continue;
            }
            _ => {}
        }
        let vals = es.iter().map(|e| e.v);
        let n = es.len() as f64;
        let v = match op {
            AggOp::Sum => vals.sum(),
            AggOp::Avg => vals.sum::<f64>() / n,
            AggOp::Count => n,
            AggOp::Group => 1.0,
            AggOp::Min => vals.fold(f64::NAN, |m, x| if m > x || m.is_nan() { x } else { m }),
            AggOp::Max => vals.fold(f64::NAN, |m, x| if m < x || m.is_nan() { x } else { m }),
            AggOp::Stdvar => stats::mean_and_var(vals).1,
            AggOp::Stddev => stats::mean_and_var(vals).1.sqrt(),
            AggOp::Quantile => {
                let raw: Vec<f64> = vals.collect();
                stats::quantile(k.unwrap_or(f64::NAN), &raw)
            }
            AggOp::Median => {
                let raw: Vec<f64> = vals.collect();
                stats::quantile(0.5, &raw)
            }
            AggOp::Topk | AggOp::Bottomk | AggOp::Zscore | AggOp::OutliersMad | AggOp::OutliersIqr => unreachable!(),
        };
        out.push(Elem { labels, v });
    }
    out
}

/// A simple selector keeps its grouping and series identity throughout a range query.
/// Prepare those once rather than rebuilding owned label vectors at every step.
fn aggregate_selector_range(ev: &Eval<'_>, start: i64, end: i64, step: i64) -> Result<Option<Vec<RangeSeries>>, String> {
    let Expr::Agg { op, param: None, without, labels: by, expr } = &ev.q.expr else { return Ok(None) };
    if !matches!(op, AggOp::Sum | AggOp::Avg | AggOp::Min | AggOp::Max | AggOp::Count) { return Ok(None); }
    let Expr::Sel(id) = expr.as_ref() else { return Ok(None) };
    let selector = &ev.q.sels[*id];
    if selector.range.is_some() { return Ok(None); }
    // Member cursors and per-step values; labels are cloned once per group below.
    let _members = ev.memory.reserve(ev.data[*id].len().saturating_mul(64))?;
    let mut groups: BTreeMap<String, (Labels, Vec<(&[Sample], usize)>)> = BTreeMap::new();
    let mut key = String::new();
    for series in &ev.data[*id] {
        let keep = |name: &String| if *without { name != "__name__" && !by.contains(name) } else { by.contains(name) };
        key.clear();
        for (name, value) in series.labels.iter().filter(|(name, _)| keep(name)) {
            key.push_str(name); key.push('='); key.push_str(value); key.push('\0');
        }
        if let Some((_, members)) = groups.get_mut(&key) { members.push((&series.samples, 0)); }
        else {
            let labels = series.labels.iter().filter(|(name, _)| keep(name)).cloned().collect();
            groups.insert(key.clone(), (labels, vec![(&series.samples, 0)]));
        }
    }
    let mut out = Vec::with_capacity(groups.len());
    for (_, (labels, mut members)) in groups {
        let mut values = Vec::with_capacity(members.len());
        let mut points = Vec::new();
        let mut t = start;
        while t <= end {
            let ts = t as i128 - selector.offset as i128;
            let lo = ts - LOOKBACK_MS as i128;
            values.clear();
            for (samples, cursor) in &mut members {
                while *cursor < samples.len() && samples[*cursor].t as i128 <= ts { *cursor += 1; }
                if let Some(index) = cursor.checked_sub(1) {
                    let sample = &samples[index];
                    // A stale latest sample suppresses the series, including older finite values.
                    if sample.t as i128 > lo && sample.v.to_bits() != STALE_NAN_BITS { values.push(sample.v); }
                }
            }
            if !values.is_empty() {
                let vals = values.iter().copied();
                let value = match op {
                    AggOp::Sum => vals.sum(),
                    AggOp::Avg => vals.sum::<f64>() / values.len() as f64,
                    AggOp::Count => values.len() as f64,
                    AggOp::Min => vals.fold(f64::NAN, |m, x| if m > x || m.is_nan() { x } else { m }),
                    AggOp::Max => vals.fold(f64::NAN, |m, x| if m < x || m.is_nan() { x } else { m }),
                    _ => unreachable!(),
                };
                points.push((t, value));
            }
            let Some(next) = t.checked_add(step) else { break };
            t = next;
        }
        if !points.is_empty() {
            ev.memory.charge(512usize.saturating_add(crate::metrics::labels_memory(&labels).saturating_mul(4))
                .saturating_add(points.len().saturating_mul(64)))?;
            out.push((labels, points));
        }
    }
    Ok(Some(out))
}

/// Evaluates `q` at every step in `[start, end]` (milliseconds), one fetch per selector.
pub fn eval_range(store: &MetricsStore, tenant: &str, q: &Query, start: i64, end: i64, step: i64) -> Result<Vec<RangeSeries>, String> {
    eval_range_accounted(store, tenant, q, start, end, step, &store.query_memory())
}

fn eval_range_accounted(store: &MetricsStore, tenant: &str, q: &Query, start: i64, end: i64, step: i64, memory: &QueryMemory) -> Result<Vec<RangeSeries>, String> {
    if step <= 0 { return Err("range query step must be positive".into()); }
    if !q.supports_range() {
        return Err(format!("invalid expression type {:?} for range query, must be scalar or instant vector", ty_name(q.ty)));
    }
    if let Some(series) = prepared_range::evaluate(store, tenant, q, start, end, step, memory)? { return Ok(series); }
    let ev = Eval::fetch_step_accounted(store, tenant, q, start, end, step, memory)?;
    if let Some(series) = prepared_threshold::evaluate(&ev, start, end, step)? { return Ok(series); }
    if let Some(series) = aggregate_selector_range(&ev, start, end, step)? { return Ok(series); }
    let ev = ev.with_workspace()?;
    let mut series: BTreeMap<String, RangeSeries> = BTreeMap::new();
    let mut t = start;
    while t <= end {
        let elems = match ev.eval(&q.expr, t)? {
            Value::Scalar(v) => vec![Elem { labels: Vec::new(), v }],
            Value::Vector(vs) => vs,
        };
        memory.charge(elems.len().saturating_mul(64))?;
        for e in elems {
            let key = labels_key(&e.labels);
            if !series.contains_key(&key) {
                memory.charge(512usize.saturating_add(crate::metrics::labels_memory(&e.labels).saturating_mul(4)))?;
            }
            let ent = series.entry(key).or_insert_with(|| (e.labels, Vec::new()));
            if ent.1.last().is_some_and(|p| p.0 == t) {
                return Err("vector cannot contain metrics with the same labelset".into());
            }
            ent.1.push((t, e.v));
        }
        let Some(next) = t.checked_add(step) else { break };
        t = next;
    }
    Ok(series.into_values().collect())
}

// ============================================================================
// HTTP API
// ============================================================================

/// Charges `out`'s capacity growth since `charged` to the query: the body is accounted at its
/// real size as it is written, instead of up front at a worst case per point.
fn charge_growth(memory: &QueryMemory, out: &String, charged: &mut usize) -> Result<(), String> {
    let cap = out.capacity();
    if cap > *charged {
        memory.charge(cap - *charged)?;
        *charged = cap;
    }
    Ok(())
}

/// Appends formatter output, which is ASCII by construction.
fn push_ascii(out: &mut String, bytes: &[u8]) {
    debug_assert!(bytes.is_ascii());
    // SAFETY: ASCII bytes are valid UTF-8.
    unsafe { out.as_mut_vec() }.extend_from_slice(bytes);
}

/// Writes `n` in decimal, zero-padded to `min_digits`, at `buf[at..]`; returns the end.
fn put_u64(buf: &mut [u8], at: usize, mut n: u64, min_digits: usize) -> usize {
    let (mut tmp, mut i) = ([b'0'; 20], 20);
    while n > 0 || 20 - i < min_digits.max(1) {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf[at..at + 20 - i].copy_from_slice(&tmp[i..]);
    at + 20 - i
}

/// Writes Rust's shortest `{}` of `v` at `buf[at..]` (24 bytes suffice), or None to defer to the
/// float formatter. serde_json picks the same shortest round-trip digits, except that it breaks
/// ties to even as Go does; its exponent forms differ from `{}`, which never uses one.
fn put_val(buf: &mut [u8], mut at: usize, v: f64) -> Option<usize> {
    if v.is_nan() || v.is_infinite() {
        let text: &[u8] = if v.is_nan() { b"NaN" } else if v > 0.0 { b"+Inf" } else { b"-Inf" };
        buf[at..at + text.len()].copy_from_slice(text);
        return Some(at + text.len());
    }
    let a = v.abs();
    if v.is_sign_negative() {
        buf[at] = b'-';
        at += 1;
    }
    if a < (1u64 << 50) as f64 && (a as u64) as f64 == a {
        return Some(put_u64(buf, at, a as u64, 1));
    }
    let mut digits = [0u8; 32];
    let mut w = &mut digits[..];
    serde_json::to_writer(&mut w, &a).ok()?;
    let len = 32 - w.len();
    let text = &digits[..len];
    if text.contains(&b'e') {
        return None;
    }
    let text = text.strip_suffix(b".0").unwrap_or(text);
    buf[at..at + text.len()].copy_from_slice(text);
    Some(at + text.len())
}

fn push_val(out: &mut String, v: f64) {
    let mut buf = [0u8; 24];
    match put_val(&mut buf, 0, v) {
        Some(end) => push_ascii(out, &buf[..end]),
        None => {
            let _ = write!(out, "{v}");
        }
    }
}

fn put_ts(buf: &mut [u8], mut at: usize, ms: i64) -> usize {
    if ms < 0 {
        buf[at] = b'-';
        at += 1;
    }
    let ms = ms.unsigned_abs();
    at = put_u64(buf, at, ms / 1000, 1);
    let (mut frac, mut digits) = (ms % 1000, 3);
    if frac != 0 {
        while frac % 10 == 0 {
            (frac, digits) = (frac / 10, digits - 1);
        }
        buf[at] = b'.';
        at = put_u64(buf, at + 1, frac, digits);
    }
    at
}

fn push_ts(out: &mut String, ms: i64) {
    let mut buf = [0u8; 24];
    let end = put_ts(&mut buf, 0, ms);
    push_ascii(out, &buf[..end]);
}

fn json_point(out: &mut String, t: i64, v: &str) {
    out.push('[');
    push_ts(out, t);
    out.push(',');
    json_str(out, v);
    out.push(']');
}

fn json_sample(out: &mut String, t: i64, v: f64) {
    // One append per point: matrix bodies run to hundreds of MB.
    let mut buf = [0u8; 56];
    buf[0] = b'[';
    let at = put_ts(&mut buf, 1, t);
    buf[at..at + 2].copy_from_slice(b",\"");
    match put_val(&mut buf, at + 2, v) {
        Some(end) => {
            buf[end..end + 2].copy_from_slice(b"\"]");
            push_ascii(out, &buf[..end + 2]);
        }
        None => {
            push_ascii(out, &buf[..at + 2]);
            push_val(out, v);
            out.push_str("\"]");
        }
    }
}

fn json_metric(out: &mut String, l: &Labels) {
    out.push_str("{\"metric\":{");
    for (i, (k, v)) in l.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_str(out, k);
        out.push(':');
        json_str(out, v);
    }
    out.push('}');
}

/// Writes matrix rows into `sink`, flushing after every point.
fn json_matrix<'a, P>(sink: &mut BodySink, series: impl Iterator<Item = (&'a Labels, P)>) -> Result<(), String>
where
    P: IntoIterator<Item = (i64, f64)>,
{
    for (i, (l, pts)) in series.enumerate() {
        if i > 0 {
            sink.out.push(',');
        }
        json_metric(&mut sink.out, l);
        sink.out.push_str(",\"values\":[");
        for (j, (t, v)) in pts.into_iter().enumerate() {
            if j > 0 {
                sink.out.push(',');
            }
            json_sample(&mut sink.out, t, v);
            sink.flush()?;
        }
        sink.out.push_str("]}");
    }
    Ok(())
}

fn parse_time(params: &HashMap<String, String>, key: &str) -> Result<Option<i64>, String> {
    match params.get(key).map(|s| s.trim()).filter(|s| !s.is_empty()) {
        None => Ok(None),
        Some(s) => s
            .parse::<f64>()
            .ok()
            .filter(|f| f.is_finite())
            .map(|f| Some((f * 1000.0).round() as i64))
            .ok_or_else(|| format!("invalid parameter {key:?}: cannot parse {s:?} to a valid timestamp (unix seconds expected)")),
    }
}

/// `/api/v1/query` (`range == false`) and `/api/v1/query_range` over already-merged request params.
pub fn http_query(store: &MetricsStore, tenant: &str, range: bool, params: &HashMap<String, String>) -> Result<String, String> {
    let memory = store.query_memory();
    match http_query_accounted(store, tenant, range, params, &memory)? {
        Body::Text(text) => Ok(text),
        Body::Stream(encode) => crate::server::collect(encode, Some(&memory)),
    }
}

fn streaming_count(store: &MetricsStore, tenant: &str, q: &Query, t: i64, memory: &QueryMemory) -> Result<Option<Vec<Elem>>, String> {
    let Expr::Agg { op: AggOp::Sum, param: None, without: false, labels, expr } = &q.expr else { return Ok(None) };
    if !labels.is_empty() { return Ok(None); }
    let Expr::Call(Func::CountOT, args) = expr.as_ref() else { return Ok(None) };
    let [Expr::Sel(id)] = args.as_slice() else { return Ok(None) };
    let selector = &q.sels[*id];
    let Some(range) = selector.range else { return Ok(None) };
    let end = t.saturating_sub(selector.offset);
    let start = end.saturating_sub(range).saturating_add(1);
    Ok(store.try_count_samples(tenant, start, end, &selector.matchers, memory).map_err(|e| e.to_string())?
        .map(|count| if count == 0 { Vec::new() } else { vec![Elem { labels: Vec::new(), v: count as f64 }] }))
}

/// Matrix bodies come back as a `Body::Stream` over the evaluated series: everything fallible
/// but the encoding itself has run by then.
pub(crate) fn http_query_accounted(store: &MetricsStore, tenant: &str, range: bool, params: &HashMap<String, String>, memory: &QueryMemory) -> Result<Body, String> {
    let src = params.get("query").map(String::as_str).unwrap_or("");
    let q = parse_accounted(src, memory)?;
    let window = QueryWindow::parse(range, params, || std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as i64))?;
    query_body(store, tenant, q, window, memory)
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum QueryWindow {
    Instant(i64),
    Range { start: i64, end: i64, step: i64 },
}

impl QueryWindow {
    pub(crate) fn parse(range: bool, params: &HashMap<String, String>, now_ms: impl FnOnce() -> i64) -> Result<Self, String> {
        if !range {
            return Ok(Self::Instant(parse_time(params, "time")?.unwrap_or_else(now_ms)));
        }
        let start = parse_time(params, "start")?.ok_or("missing parameter \"start\"")?;
        let end = parse_time(params, "end")?.ok_or("missing parameter \"end\"")?;
        let step = match params.get("step").map(|s| s.trim()).filter(|s| !s.is_empty()) {
            None => DEFAULT_STEP_MS,
            Some(s) => s
                .parse::<f64>()
                .ok()
                .map(|f| (f * 1000.0).round() as i64)
                .or_else(|| parse_duration(s))
                .ok_or_else(|| format!("invalid parameter \"step\": cannot parse {s:?} to a valid duration"))?,
        };
        if end < start {
            return Err("end timestamp must not be before start time".into());
        }
        if step <= 0 {
            return Err("zero or negative query resolution step widths are not accepted. Try a positive integer".into());
        }
        if (end as i128 - start as i128) / step as i128 > MAX_POINTS as i128 {
            return Err("exceeded maximum resolution of 11,000 points per timeseries. Try decreasing the query resolution (?step=XX)".into());
        }
        Ok(Self::Range { start, end, step })
    }

    pub(crate) fn head_selections(self, q: &Query) -> Vec<crate::fleet::HeadSelection> {
        let bounds = match self {
            Self::Instant(t) => (t, t),
            Self::Range { start, end, .. } if q.supports_range() => (start, end),
            Self::Range { .. } => return Vec::new(),
        };
        q.head_selections(Some(bounds))
    }
}

pub(crate) fn parse_accounted(src: &str, memory: &QueryMemory) -> Result<Query, String> {
    memory.charge(src.len().saturating_mul(32).saturating_add(4096))?;
    parse(src).map_err(|e| format!("invalid parameter \"query\": {e}"))
}

pub(crate) fn query_body(store: &MetricsStore, tenant: &str, q: Query, timing: QueryWindow, memory: &QueryMemory) -> Result<Body, String> {
    let t = match timing {
        QueryWindow::Instant(t) => t,
        QueryWindow::Range { start, end, step } => {
            let series = eval_range_accounted(store, tenant, &q, start, end, step, memory)?;
            return Ok(Body::Stream(Box::new(move |sink| {
                sink.out.push_str(MATRIX_HEAD);
                json_matrix(sink, series.iter().map(|(l, p)| (l, p.iter().copied())))?;
                sink.out.push_str("]}}");
                Ok(())
            })));
        }
    };
    let mut out = String::from("{\"status\":\"success\",\"data\":{\"resultType\":");
    match (&q.ty, &q.expr) {
        (Ty::Str, Expr::Str(s)) => {
            out.push_str("\"string\",\"result\":");
            json_point(&mut out, t, s);
        }
        (Ty::Matrix, Expr::Sel(id)) => {
            let mut ev = Eval::fetch_accounted(store, tenant, &q, t, t, memory)?;
            let (lo, hi, _) = ev.windows(*id, t);
            let series = std::mem::take(&mut ev.data[*id]);
            return Ok(Body::Stream(Box::new(move |sink| {
                sink.out.push_str(MATRIX_HEAD);
                let wins = series.iter().map(|sd| (&sd.labels, window(&sd.samples, lo, hi))).filter(|(_, w)| !w.is_empty());
                json_matrix(sink, wins.map(|(l, w)| (l, w.iter().map(|s| (s.t, s.v)))))?;
                sink.out.push_str("]}}");
                Ok(())
            })));
        }
        (Ty::Matrix, _) => {
            let ev = Eval::fetch_accounted(store, tenant, &q, t, t, memory)?.with_workspace()?;
            let (lo, hi, series) = ev.matrix_series(&q.expr, t)?;
            let owned: Vec<RangeSeries> = series
                .iter()
                .filter_map(|sd| {
                    let w = window(&sd.samples, lo, hi);
                    (!w.is_empty()).then(|| (sd.labels.clone(), w.iter().map(|s| (s.t, s.v)).collect()))
                })
                .collect();
            return Ok(Body::Stream(Box::new(move |sink| {
                sink.out.push_str(MATRIX_HEAD);
                json_matrix(sink, owned.iter().map(|(l, p)| (l, p.iter().copied())))?;
                sink.out.push_str("]}}");
                Ok(())
            })));
        }
        (Ty::Vector, Expr::Sel(id)) => {
            // Store rows are distinct series: write them without evaluator copies or a duplicate check.
            let ev = Eval::fetch_accounted(store, tenant, &q, t, t, memory)?;
            let ts = t - q.sels[*id].offset;
            let scratch = memory.scoped();
            let parts = crate::query_parallel::map_chunks(&ev.data[*id], 1024, memory, |rows| {
                let (mut part, mut charged) = (String::new(), 0);
                for sd in rows {
                    let Some(v) = instant_value(&sd.samples, ts) else { continue };
                    json_metric(&mut part, &sd.labels);
                    part.push_str(",\"value\":");
                    json_sample(&mut part, t, v);
                    part.push_str("},");
                    charge_growth(&scratch, &part, &mut charged)?;
                }
                Ok(part)
            })?;
            out.push_str("\"vector\",\"result\":[");
            let bytes: usize = parts.iter().map(String::len).sum();
            memory.charge(bytes)?;
            out.reserve(bytes + 3);
            for part in &parts { out.push_str(part); }
            if bytes > 0 { out.pop(); }
            out.push(']');
        }
        (Ty::Scalar | Ty::Vector, _) => {
            let streamed = streaming_count(store, tenant, &q, t, memory)?;
            let ev = if streamed.is_none() { Some(Eval::fetch_accounted(store, tenant, &q, t, t, memory)?.with_workspace()?) } else { None };
            let value = match streamed { Some(rows) => Value::Vector(rows), None => ev.as_ref().unwrap().eval(&q.expr, t)? };
            match value {
                Value::Scalar(v) => {
                    out.push_str("\"scalar\",\"result\":");
                    json_sample(&mut out, t, v);
                }
                Value::Vector(vs) => {
                    let mut seen = HashSet::new();
                    let mut charged = out.capacity();
                    out.push_str("\"vector\",\"result\":[");
                    for (i, e) in vs.iter().enumerate() {
                        if !seen.insert(labels_key(&e.labels)) {
                            return Err("vector cannot contain metrics with the same labelset".into());
                        }
                        if i > 0 {
                            out.push(',');
                        }
                        json_metric(&mut out, &e.labels);
                        out.push_str(",\"value\":");
                        json_sample(&mut out, t, e.v);
                        out.push('}');
                        charge_growth(memory, &out, &mut charged)?;
                    }
                    out.push(']');
                }
            }
        }
        _ => return Err(format!("unsupported top-level {} expression", ty_name(q.ty))),
    }
    out.push_str("}}");
    Ok(Body::Text(out))
}

// ============================================================================
// Regex (RE2 subset, fully anchored as Prometheus applies it)
// ============================================================================

#[derive(Clone, Debug)]
enum Inst {
    Char(char),
    Any,
    Class(Vec<(char, char)>, bool),
    Split(usize, usize),
    Jmp(usize),
    Save(usize),
    Bol,
    Eol,
    Match,
}

enum Node {
    Char(char),
    Any,
    Class(Vec<(char, char)>, bool),
    Cat(Vec<Node>),
    Alt(Vec<Node>),
    Cap(Box<Node>, usize),
    Rep(Box<Node>, u32, Option<u32>, bool),
    Bol,
    Eol,
}

/// Backtracking matcher with a visited set per (instruction, position), so matching is
/// O(program x input) and `.` matches newlines (Prometheus wraps patterns in `^(?s:...)$`).
#[derive(Clone, Debug)]
pub struct Regex {
    prog: Vec<Inst>,
    ncap: usize,
    names: Vec<Option<String>>,
    fold: bool,
}

fn lower(c: char) -> char {
    c.to_lowercase().next().unwrap_or(c)
}

impl Regex {
    pub fn new(pat: &str) -> Result<Regex, String> {
        let (fold, body) = match pat.strip_prefix("(?i)") {
            Some(rest) => (true, rest),
            None => (false, pat),
        };
        let mut p = ReParser { c: body.chars().collect(), i: 0, names: vec![None] };
        let wrap = |e: String| format!("unsupported regex {pat:?}: {e}");
        let node = p.alt().map_err(wrap)?;
        if p.i < p.c.len() {
            return Err(wrap(format!("unexpected `{}`", p.c[p.i])));
        }
        let mut prog = Vec::new();
        emit(&node, fold, &mut prog).map_err(wrap)?;
        prog.push(Inst::Match);
        Ok(Regex { prog, ncap: p.names.len(), names: p.names, fold })
    }

    pub fn is_match(&self, s: &str) -> bool {
        self.captures(s).is_some()
    }

    /// Full-match capture groups (group 0 is the whole input), or `None` on no match.
    pub fn captures(&self, s: &str) -> Option<Vec<Option<String>>> {
        let orig: Vec<char> = s.chars().collect();
        let inp: Vec<char> = if self.fold { orig.iter().map(|&c| lower(c)).collect() } else { orig.clone() };
        let (n, w) = (inp.len(), inp.len() + 1);
        let mut visited = vec![0u64; (self.prog.len() * w).div_ceil(64)];
        let mut caps: Vec<Option<usize>> = vec![None; self.ncap * 2];
        enum Job {
            Run(usize, usize),
            Restore(usize, Option<usize>),
        }
        let mut stack = vec![Job::Run(0, 0)];
        while let Some(job) = stack.pop() {
            let (mut pc, mut sp) = match job {
                Job::Restore(slot, old) => {
                    caps[slot] = old;
                    continue;
                }
                Job::Run(pc, sp) => (pc, sp),
            };
            loop {
                let key = pc * w + sp;
                if visited[key / 64] & (1 << (key % 64)) != 0 {
                    break;
                }
                visited[key / 64] |= 1 << (key % 64);
                let step = match &self.prog[pc] {
                    Inst::Char(c) => sp < n && inp[sp] == *c,
                    Inst::Any => sp < n,
                    Inst::Class(r, neg) => sp < n && self.in_class(r, inp[sp]) != *neg,
                    Inst::Split(a, b) => {
                        stack.push(Job::Run(*b, sp));
                        pc = *a;
                        continue;
                    }
                    Inst::Jmp(a) => {
                        pc = *a;
                        continue;
                    }
                    Inst::Save(slot) => {
                        stack.push(Job::Restore(*slot, caps[*slot]));
                        caps[*slot] = Some(sp);
                        pc += 1;
                        continue;
                    }
                    Inst::Bol if sp == 0 => {
                        pc += 1;
                        continue;
                    }
                    Inst::Eol if sp == n => {
                        pc += 1;
                        continue;
                    }
                    Inst::Bol | Inst::Eol => false,
                    Inst::Match if sp == n => {
                        caps[0] = Some(0);
                        caps[1] = Some(n);
                        let group = |g: usize| match (caps[2 * g], caps[2 * g + 1]) {
                            (Some(a), Some(b)) if a <= b => Some(orig[a..b].iter().collect()),
                            _ => None,
                        };
                        return Some((0..self.ncap).map(group).collect());
                    }
                    Inst::Match => false,
                };
                if !step {
                    break;
                }
                pc += 1;
                sp += 1;
            }
        }
        None
    }

    fn in_class(&self, r: &[(char, char)], c: char) -> bool {
        let hit = |c: char| r.iter().any(|&(lo, hi)| lo <= c && c <= hi);
        hit(c) || (self.fold && c.to_uppercase().next().is_some_and(|u| u != c && hit(u)))
    }
}

const MAX_PROG: usize = 20_000;

fn emit(n: &Node, fold: bool, p: &mut Vec<Inst>) -> Result<(), String> {
    if p.len() > MAX_PROG {
        return Err("pattern too large".into());
    }
    match n {
        Node::Char(c) => p.push(Inst::Char(if fold { lower(*c) } else { *c })),
        Node::Any => p.push(Inst::Any),
        Node::Class(r, neg) => p.push(Inst::Class(r.clone(), *neg)),
        Node::Bol => p.push(Inst::Bol),
        Node::Eol => p.push(Inst::Eol),
        Node::Cat(v) => {
            for x in v {
                emit(x, fold, p)?;
            }
        }
        Node::Cap(x, g) => {
            p.push(Inst::Save(2 * g));
            emit(x, fold, p)?;
            p.push(Inst::Save(2 * g + 1));
        }
        Node::Alt(v) => {
            let mut jumps = Vec::new();
            for (k, x) in v.iter().enumerate() {
                if k + 1 == v.len() {
                    emit(x, fold, p)?;
                    break;
                }
                let split = p.len();
                p.push(Inst::Split(split + 1, 0));
                emit(x, fold, p)?;
                jumps.push(p.len());
                p.push(Inst::Jmp(0));
                p[split] = Inst::Split(split + 1, p.len());
            }
            let end = p.len();
            for j in jumps {
                p[j] = Inst::Jmp(end);
            }
        }
        Node::Rep(x, min, max, greedy) => {
            let split = |at: usize, out: usize| if *greedy { Inst::Split(at + 1, out) } else { Inst::Split(out, at + 1) };
            for _ in 0..*min {
                emit(x, fold, p)?;
            }
            match max {
                None => {
                    let l = p.len();
                    p.push(Inst::Jmp(0));
                    emit(x, fold, p)?;
                    p.push(Inst::Jmp(l));
                    p[l] = split(l, p.len());
                }
                Some(mx) => {
                    let mut splits = Vec::new();
                    for _ in *min..*mx {
                        splits.push(p.len());
                        p.push(Inst::Jmp(0));
                        emit(x, fold, p)?;
                    }
                    let out = p.len();
                    for s in splits {
                        p[s] = split(s, out);
                    }
                }
            }
        }
    }
    Ok(())
}

struct ReParser {
    c: Vec<char>,
    i: usize,
    names: Vec<Option<String>>,
}

impl ReParser {
    fn peek(&self) -> Option<char> {
        self.c.get(self.i).copied()
    }

    fn eat(&mut self, s: &str) -> bool {
        let n = s.chars().count();
        let hit = self.c.len() >= self.i + n && self.c[self.i..self.i + n].iter().copied().eq(s.chars());
        if hit {
            self.i += n;
        }
        hit
    }

    fn alt(&mut self) -> Result<Node, String> {
        let mut alts = vec![self.cat()?];
        while self.eat("|") {
            alts.push(self.cat()?);
        }
        Ok(if alts.len() == 1 { alts.pop().unwrap() } else { Node::Alt(alts) })
    }

    fn cat(&mut self) -> Result<Node, String> {
        let mut items = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let atom = self.atom()?;
            items.push(self.quant(atom)?);
        }
        Ok(Node::Cat(items))
    }

    fn num(&mut self) -> Option<u32> {
        let st = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        self.c[st..self.i].iter().collect::<String>().parse().ok()
    }

    /// `{n}`, `{n,}` or `{n,m}`; anything else leaves `{` to be read as a literal.
    fn counted(&mut self) -> Option<(u32, Option<u32>)> {
        let save = self.i;
        let r = self.eat("{").then_some(()).and_then(|_| {
            let min = self.num()?;
            let max = if !self.eat(",") {
                Some(min)
            } else if self.peek() == Some('}') {
                None
            } else {
                Some(self.num()?)
            };
            self.eat("}").then_some((min, max))
        });
        if r.is_none() {
            self.i = save;
        }
        r
    }

    fn quant(&mut self, atom: Node) -> Result<Node, String> {
        let (min, max) = match self.peek() {
            Some('{') => match self.counted() {
                Some((min, max)) if min > 1000 || max.is_some_and(|m| m > 1000 || m < min) => {
                    return Err("bad repetition count".into());
                }
                Some(mm) => mm,
                None => return Ok(atom),
            },
            Some(c @ ('*' | '+' | '?')) => {
                self.i += 1;
                match c {
                    '*' => (0, None),
                    '+' => (1, None),
                    _ => (0, Some(1)),
                }
            }
            _ => return Ok(atom),
        };
        let greedy = !self.eat("?");
        if matches!(self.peek(), Some('*' | '+' | '?')) {
            return Err("invalid nested repetition operator".into());
        }
        Ok(Node::Rep(Box::new(atom), min, max, greedy))
    }

    fn atom(&mut self) -> Result<Node, String> {
        let c = self.peek().ok_or("unexpected end")?;
        self.i += 1;
        Ok(match c {
            '(' => {
                let name = if self.eat("?:") {
                    None
                } else if self.eat("?P<") || self.eat("?<") {
                    let end = self.c[self.i..].iter().position(|&x| x == '>').ok_or("unterminated group name")?;
                    let n: String = self.c[self.i..self.i + end].iter().collect();
                    self.i += end + 1;
                    Some(Some(n))
                } else if self.peek() == Some('?') {
                    return Err("group flags other than a leading (?i) are not supported".into());
                } else {
                    Some(None)
                };
                let g = name.map(|n| {
                    self.names.push(n);
                    self.names.len() - 1
                });
                let inner = self.alt()?;
                if !self.eat(")") {
                    return Err("missing `)`".into());
                }
                match g {
                    Some(g) => Node::Cap(Box::new(inner), g),
                    None => inner,
                }
            }
            '.' => Node::Any,
            '^' => Node::Bol,
            '$' => Node::Eol,
            '[' => self.class()?,
            '\\' => match self.escape()? {
                Ok(ch) => Node::Char(ch),
                Err((r, neg)) => Node::Class(r, neg),
            },
            '*' | '+' | '?' => return Err(format!("missing argument to repetition operator `{c}`")),
            c => Node::Char(c),
        })
    }

    #[allow(clippy::type_complexity)]
    fn escape(&mut self) -> Result<Result<char, (Vec<(char, char)>, bool)>, String> {
        let c = self.peek().ok_or("trailing backslash")?;
        self.i += 1;
        let digit = vec![('0', '9')];
        let word = vec![('0', '9'), ('A', 'Z'), ('_', '_'), ('a', 'z')];
        let space = vec![('\t', '\n'), ('\x0c', '\r'), (' ', ' ')];
        Ok(match c {
            'd' => Err((digit, false)),
            'D' => Err((digit, true)),
            'w' => Err((word, false)),
            'W' => Err((word, true)),
            's' => Err((space, false)),
            'S' => Err((space, true)),
            'n' => Ok('\n'),
            't' => Ok('\t'),
            'r' => Ok('\r'),
            'f' => Ok('\x0c'),
            'v' => Ok('\x0b'),
            c if c.is_ascii_punctuation() => Ok(c),
            c => return Err(format!("unsupported escape `\\{c}`")),
        })
    }

    fn class(&mut self) -> Result<Node, String> {
        let neg = self.eat("^");
        let mut r = Vec::new();
        let mut first = true;
        loop {
            let c = self.peek().ok_or("missing `]`")?;
            self.i += 1;
            if c == ']' && !first {
                break;
            }
            first = false;
            if c == '[' && self.peek() == Some(':') {
                return Err("POSIX character classes are not supported".into());
            }
            let lo = if c == '\\' {
                match self.escape()? {
                    Ok(ch) => ch,
                    Err((set, false)) => {
                        r.extend(set);
                        continue;
                    }
                    Err(_) => return Err("negated escapes inside `[...]` are not supported".into()),
                }
            } else {
                c
            };
            if self.peek() == Some('-') && self.c.get(self.i + 1).is_some_and(|&x| x != ']') {
                self.i += 1;
                let h = self.peek().ok_or("missing `]`")?;
                self.i += 1;
                let hi = if h == '\\' {
                    self.escape()?.map_err(|_| "invalid class range".to_string())?
                } else {
                    h
                };
                if hi < lo {
                    return Err("invalid class range".into());
                }
                r.push((lo, hi));
            } else {
                r.push((lo, lo));
            }
        }
        Ok(Node::Class(r, neg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::{EngineConfig, MemBucket};

    #[test]
    fn number_formatting_matches_display() {
        for v in [0.0, -0.0, -12.5, 0.1 + 0.2, 12.345, 1e-7, 1e15, 1e16, 1e23, 5e-324,
            f64::MAX, (1u64 << 50) as f64, 9007199254740991.0, 4503599627370495.5] {
            let mut got = String::new();
            push_val(&mut got, v);
            assert_eq!(got, format!("{v}"));
        }
        // Random mantissas at every exponent where the digits are positional, and ratios.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || { state ^= state << 13; state ^= state >> 7; state ^= state << 17; state };
        for i in 0..200_000u64 {
            let bits = next();
            let exponent = 1023 - 30 + (i % 90);
            let v = match i % 3 {
                0 => f64::from_bits((bits & ((1 << 52) - 1)) | (exponent << 52) | (bits & (1 << 63))),
                1 => (bits % 100_000) as f64 / ((bits >> 32) % 1_000_000 + 1) as f64,
                _ => f64::from_bits(bits),
            };
            if !v.is_finite() { continue; }
            let (mut got, display) = (String::new(), format!("{v}"));
            push_val(&mut got, v);
            // Where two shortest digit strings are equally near, serde_json rounds half to even as Go
            // does and Display does not; both read back as `v`.
            assert_eq!(got.len(), display.len(), "{bits:#x}");
            assert_eq!(got.parse::<f64>().map(f64::to_bits), Ok(v.to_bits()), "{bits:#x}");
        }
        for (ms, expected) in [(0, "0"), (-1, "-0.001"), (999, "0.999"), (-1000, "-1"),
            (1010, "1.01"), (1100, "1.1"), (i64::MIN, "-9223372036854775.808"),
            (i64::MAX, "9223372036854775.807")] {
            let mut got = String::new();
            push_ts(&mut got, ms);
            assert_eq!(got, expected);
        }
    }

    #[test]
    fn streaming_count_matches_materialized_evaluation_and_overlap_fallback() {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        for base in [0, 10_000] {
            let rows: Vec<_> = (0..4).map(|i| SeriesData {
                labels: lbl(&[("__name__", "probe"), ("id", &format!("{i:04}"))]),
                samples: vec![
                    Sample { t: base, v: f64::NAN }, Sample { t: base + 1000, v: 1.0 },
                    Sample { t: base + 2000, v: f64::from_bits(STALE_NAN_BITS) },
                    Sample { t: base + 1000, v: if i % 2 == 0 { 2.0 } else { f64::from_bits(STALE_NAN_BITS) } },
                ],
            }).collect();
            s.append("t", &rows);
            s.flush("t").unwrap();
        }
        for src in ["sum(count_over_time(probe[20s]))", "sum(count_over_time(probe[2s] offset 10s))",
            "sum(count_over_time(probe{id!=\"0000\"}[20s]))", "sum(count_over_time(absent[20s]))"] {
            let q = parse(src).unwrap();
            let actual = streaming_count(&s, "t", &q, 12_000, &s.query_memory()).unwrap().unwrap();
            let ev = Eval::fetch(&s, "t", &q, 12_000, 12_000).unwrap();
            let Value::Vector(expected) = ev.eval(&q.expr, 12_000).unwrap() else { panic!() };
            assert_eq!(actual.len(), expected.len(), "{src}");
            for (a, b) in actual.iter().zip(expected) { assert_eq!((&a.labels, a.v), (&b.labels, b.v), "{src}"); }
        }
        let q = parse("sum(count_over_time(probe[20s]))").unwrap();
        let rows = [SeriesData { labels: lbl(&[("__name__", "probe"), ("id", "0000")]), samples: vec![Sample { t: 1000, v: 3.0 }] }];
        s.append("t", &rows);
        assert!(streaming_count(&s, "t", &q, 12_000, &s.query_memory()).unwrap().is_none());
        let pending = s.detach("t").unwrap();
        assert!(streaming_count(&s, "t", &q, 12_000, &s.query_memory()).unwrap().is_none());
        s.persist("t", pending).unwrap();
        assert!(streaming_count(&s, "t", &q, 12_000, &s.query_memory()).unwrap().is_none());
        let params = HashMap::from([("query".into(), "sum(count_over_time(probe[20s]))".into()), ("time".into(), "12".into())]);
        assert!(http_query(&s, "t", false, &params).unwrap().contains("\"12\""));
    }

    #[test]
    fn streaming_count_completes_when_series_materialization_exceeds_budget() {
        let cfg = EngineConfig::default().with_resource_limits(crate::resources::ResourceLimits {
            memory_bytes: 512 << 10, ..Default::default()
        });
        let resources = cfg.resources.clone();
        let s = MetricsStore::new(MemBucket::new(), cfg, 1 << 20);
        for t in [1000, 2000] {
            let rows: Vec<_> = (0..600).map(|i| SeriesData {
                labels: lbl(&[("__name__", "probe"), ("id", &format!("{i:04}")), ("padding", &"x".repeat(256))]),
                samples: vec![Sample { t, v: 1.0 }],
            }).collect();
            s.append("t", &rows);
            s.flush("t").unwrap();
        }
        let mut params = HashMap::from([("query".into(), "sum(count_over_time(probe[1h]))".into()), ("time".into(), "2".into())]);
        for _ in 0..2 { assert!(http_query(&s, "t", false, &params).unwrap().contains("\"1200\"")); }
        params.insert("query".into(), "count_over_time(probe[1h])".into());
        assert!(http_query(&s, "t", false, &params).unwrap_err().starts_with("resource exhausted:"));
        drop(s);
        assert_eq!(resources.memory().used(), 0);
    }

    #[test]
    fn high_cardinality_aggregate_rejects_before_materializing_head_or_disk() {
        for flushed in [false, true] {
            let cfg = EngineConfig::default().with_resource_limits(crate::resources::ResourceLimits {
                memory_bytes: 256 << 10, ..Default::default()
            });
            let resources = cfg.resources.clone();
            let s = MetricsStore::new(MemBucket::new(), cfg, 1 << 20);
            let rows: Vec<_> = (0..256).map(|i| SeriesData {
                labels: lbl(&[("__name__", "probe"), ("id", &format!("{i:04}")), ("padding", &"x".repeat(256))]),
                samples: vec![Sample { t: 1000, v: 1.0 }],
            }).collect();
            s.append("t", &rows);
            if flushed { s.flush("t").unwrap(); }
            let params = HashMap::from([("query".into(), "max(count_over_time(probe[1h]))".into()), ("time".into(), "1".into())]);
            for _ in 0..3 {
                let error = http_query(&s, "t", false, &params).unwrap_err();
                assert!(error.starts_with("resource exhausted:"), "{error}");
                let selective = HashMap::from([("query".into(), "sum(count_over_time(probe{id=\"0000\"}[1h]))".into()), ("time".into(), "1".into())]);
                let result = http_query(&s, "t", false, &selective).unwrap();
                assert!(result.contains("\"value\":[1,\"1\"]"), "{result}");
            }
            drop(s);
            assert_eq!(resources.memory().used(), 0);
        }
    }

    #[test]
    fn range_output_expansion_is_bounded_and_failure_releases_reservations() {
        let cfg = EngineConfig::default().with_resource_limits(crate::resources::ResourceLimits {
            memory_bytes: 64 << 10, ..Default::default()
        });
        let resources = cfg.resources.clone();
        let s = MetricsStore::new(MemBucket::new(), cfg, 0);
        let mut params = HashMap::from([
            ("query".into(), "vector(1)".into()), ("start".into(), "0".into()),
            ("end".into(), "10000".into()), ("step".into(), "1".into()),
        ]);
        assert!(http_query(&s, "t", true, &params).unwrap_err().starts_with("resource exhausted:"));
        assert_eq!(resources.memory().used(), 0);
        // Fits evaluation, and the body is charged at about its real size rather than at a worst
        // case of 1 KiB per point, which this budget would refuse.
        params.insert("end".into(), "100".into());
        let result = http_query(&s, "t", true, &params).unwrap();
        assert!(result.contains("[[0,\"1\"],[1,\"1\"],[2,\"1\"],"), "{result}");
        assert!(resources.memory().peak_used() as usize >= result.len());
        assert_eq!(resources.memory().used(), 0);
    }

    #[test]
    fn matrix_bodies_stream_byte_identical() {
        let s = store();
        for (range, query) in [(false, &[("query", "{__name__=~\".+\"}[10m]"), ("time", "600")][..]),
            (true, &[("query", "rate(http_requests_total[1m])"), ("start", "60"), ("end", "600"), ("step", "15")][..])] {
            let params: HashMap<String, String> = query.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            let buffered = http_query(&s, "t", range, &params).unwrap();
            let Body::Stream(encode) = http_query_accounted(&s, "t", range, &params, &s.query_memory()).unwrap() else { panic!("not streamed") };
            assert_eq!(String::from_utf8(crate::server::streamed(encode, 128)).unwrap(), buffered);
        }
    }

    fn lbl(pairs: &[(&str, &str)]) -> Labels {
        let mut l: Labels = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        l.sort();
        l
    }

    /// 15 s scrapes over 0..=600 s. Counter `instance="a"` resets at 300 s (to 15, i.e. 15 increments
    /// after the reset), so every series has a constant true rate.
    fn store() -> MetricsStore {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig { owner: "w1".into(), ..Default::default() }, 4 << 20);
        let defs: Vec<(Labels, Box<dyn Fn(f64) -> f64>)> = vec![
            (lbl(&[("__name__", "http_requests_total"), ("service", "api"), ("instance", "a")]), Box::new(|t| if t < 300.0 { t } else { t - 285.0 })),
            (lbl(&[("__name__", "http_requests_total"), ("service", "api"), ("instance", "b")]), Box::new(|t| 2.0 * t)),
            (lbl(&[("__name__", "http_requests_total"), ("service", "web"), ("instance", "c")]), Box::new(|t| 0.5 * t)),
            (lbl(&[("__name__", "cpu_usage"), ("host", "h1")]), Box::new(|_| 0.25)),
            (lbl(&[("__name__", "cpu_usage"), ("host", "h2")]), Box::new(|_| 0.5)),
            (lbl(&[("__name__", "cpu_usage"), ("host", "h3")]), Box::new(|_| 0.75)),
            (lbl(&[("__name__", "req_seconds_bucket"), ("le", "0.1")]), Box::new(|t| t)),
            (lbl(&[("__name__", "req_seconds_bucket"), ("le", "0.5")]), Box::new(|t| 3.0 * t)),
            (lbl(&[("__name__", "req_seconds_bucket"), ("le", "+Inf")]), Box::new(|t| 4.0 * t)),
        ];
        // First half goes to a flushed object, second half stays in the head.
        for (lo, hi) in [(0, 20), (21, 40)] {
            let batch: Vec<SeriesData> = defs
                .iter()
                .map(|(labels, f)| SeriesData {
                    labels: labels.clone(),
                    samples: (lo..=hi).map(|i| Sample { t: i * 15_000, v: f((i * 15) as f64) }).collect(),
                })
                .collect();
            s.append("t", &batch);
            if lo == 0 {
                s.flush("t").unwrap();
            }
        }
        s
    }

    fn range(s: &MetricsStore, q: &str, start: i64, end: i64, step: i64) -> Vec<RangeSeries> {
        eval_range(s, "t", &parse(q).unwrap_or_else(|e| panic!("{q}: {e}")), start * 1000, end * 1000, step * 1000)
            .unwrap_or_else(|e| panic!("{q}: {e}"))
    }

    fn at(s: &MetricsStore, q: &str, t: i64) -> Vec<(Labels, f64)> {
        range(s, q, t, t, 1).into_iter().map(|(l, p)| (l, p[0].1)).collect()
    }

    fn assert_vals(got: &[(Labels, f64)], want: &[(&[(&str, &str)], f64)]) {
        assert_eq!(got.len(), want.len(), "{got:?}");
        for (l, v) in want {
            let (_, g) = got.iter().find(|(gl, _)| *gl == lbl(l)).unwrap_or_else(|| panic!("{l:?} missing in {got:?}"));
            assert!((g - v).abs() < 1e-9, "{l:?}: got {g}, want {v}");
        }
    }

    #[test]
    fn test_rate_increase_handle_counter_resets() {
        let s = store();
        let rates: &[(&[(&str, &str)], f64)] = &[
            (&[("service", "api"), ("instance", "a")], 1.0),
            (&[("service", "api"), ("instance", "b")], 2.0),
            (&[("service", "web"), ("instance", "c")], 0.5),
        ];
        assert_vals(&at(&s, "rate(http_requests_total[1m])", 600), rates);
        // The window (270 s, 330 s] spans the reset at 300 s.
        assert_vals(&at(&s, "rate(http_requests_total{instance=\"a\"}[1m])", 330), &[(rates[0].0, 1.0)]);
        assert_vals(&at(&s, "increase(http_requests_total{instance=\"a\"}[1m])", 600), &[(rates[0].0, 60.0)]);
        assert_vals(&at(&s, "irate(http_requests_total{instance=\"a\"}[1m])", 300), &[(rates[0].0, 1.0)]);
        assert_vals(&at(&s, "rate(http_requests_total{instance=\"a\"}[1m] offset 5m)", 600), &[(rates[0].0, 1.0)]);
        assert_vals(&at(&s, "last_over_time(cpu_usage{host=\"h1\"}[1m])", 600), &[(&[("__name__", "cpu_usage"), ("host", "h1")], 0.25)]);
        assert_vals(&at(&s, "deriv(http_requests_total{instance=\"b\"}[2m])", 600), &[(rates[1].0, 2.0)]);
    }

    #[test]
    fn test_sum_by_over_range_steps() {
        let s = store();
        for q in ["sum by (service) (rate(http_requests_total[1m]))", "sum(rate(http_requests_total[1m])) by (service)"] {
            let r = range(&s, q, 120, 600, 60);
            assert_eq!(r.len(), 2, "{q}");
            for (l, pts) in &r {
                assert_eq!(pts.len(), 9, "{q}: steps 120..=600 by 60");
                assert_eq!(pts.iter().map(|p| p.0).collect::<Vec<_>>(), (2..=10).map(|i| i * 60_000).collect::<Vec<_>>());
                let want = if label(l, "service") == "api" { 3.0 } else { 0.5 };
                assert!(pts.iter().all(|p| (p.1 - want).abs() < 1e-9), "{q}: {l:?} {pts:?}");
            }
        }
        assert_vals(&at(&s, "count without (instance) (http_requests_total)", 600), &[(&[("service", "api")], 2.0), (&[("service", "web")], 1.0)]);
    }

    #[test]
    fn test_histogram_quantile() {
        let s = store();
        // Per-second bucket rates 1 / 3 / 4 for le 0.1 / 0.5 / +Inf.
        for (q, want) in [(0.5, 0.3), (0.375, 0.2), (0.9, 0.5)] {
            let got = at(&s, &format!("histogram_quantile({q}, sum by (le) (rate(req_seconds_bucket[1m])))"), 600);
            assert_vals(&got, &[(&[], want)]);
        }
    }

    #[test]
    fn test_arithmetic_comparison_topk() {
        let s = store();
        const H1: &[(&str, &str)] = &[("host", "h1")];
        const H2: &[(&str, &str)] = &[("host", "h2")];
        const H3: &[(&str, &str)] = &[("host", "h3")];
        const N1: &[(&str, &str)] = &[("__name__", "cpu_usage"), ("host", "h1")];
        const N2: &[(&str, &str)] = &[("__name__", "cpu_usage"), ("host", "h2")];
        const N3: &[(&str, &str)] = &[("__name__", "cpu_usage"), ("host", "h3")];
        assert_vals(&at(&s, "cpu_usage * 100", 600), &[(H1, 25.0), (H2, 50.0), (H3, 75.0)]);
        assert_vals(&at(&s, "100 - cpu_usage * 100", 600), &[(H1, 75.0), (H2, 50.0), (H3, 25.0)]);
        assert_vals(&at(&s, "cpu_usage > 0.4", 600), &[(N2, 0.5), (N3, 0.75)]);
        assert_vals(&at(&s, "0.4 < cpu_usage", 600), &[(N2, 0.5), (N3, 0.75)]);
        assert_vals(&at(&s, "cpu_usage > bool 0.4", 600), &[(H1, 0.0), (H2, 1.0), (H3, 1.0)]);
        assert_vals(&at(&s, "topk(2, cpu_usage)", 600), &[(N3, 0.75), (N2, 0.5)]);
        assert_vals(&at(&s, "bottomk(1, cpu_usage)", 600), &[(N1, 0.25)]);
        assert_vals(&at(&s, "cpu_usage / cpu_usage", 600), &[(H1, 1.0), (H2, 1.0), (H3, 1.0)]);
        assert_vals(&at(&s, "max(cpu_usage) - min(cpu_usage)", 600), &[(&[], 0.5)]);
        assert_vals(&at(&s, "cpu_usage{host=~\"(h1|h3)\"}", 600), &[(N1, 0.25), (N3, 0.75)]);
        assert_vals(&at(&s, "cpu_usage{host!~\"h[12]\"}", 600), &[(N3, 0.75)]);
        assert_vals(&at(&s, "label_replace(cpu_usage{host=\"h2\"}, \"n\", \"$1\", \"host\", \"h(\\\\d)\")", 600), &[(&[("__name__", "cpu_usage"), ("host", "h2"), ("n", "2")], 0.5)]);
        assert_vals(&at(&s, "clamp_max(cpu_usage, 0.3)", 600), &[(H1, 0.25), (H2, 0.3), (H3, 0.3)]);
        assert_vals(&at(&s, "absent(nope{job=\"x\"})", 600), &[(&[("job", "x")], 1.0)]);
        assert_vals(&at(&s, "time() + 1", 600), &[(&[], 601.0)]);
        // Instant selectors look back 5 minutes, left-open: the last sample at 600 s is gone at 900 s.
        assert_eq!(at(&s, "cpu_usage", 899).len(), 3);
        assert!(at(&s, "cpu_usage", 900).is_empty());
    }

    #[test]
    fn test_http_shapes_and_rejections() {
        let s = store();
        let call = |range: bool, kv: &[(&str, &str)]| {
            let p: HashMap<String, String> = kv.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
            http_query(&s, "t", range, &p)
        };
        let m = call(true, &[("query", "sum by (host) (cpu_usage{host=~\"h1|h2\"} * 2)"), ("start", "540"), ("end", "600"), ("step", "1m")]).unwrap();
        assert_eq!(
            m,
            r#"{"status":"success","data":{"resultType":"matrix","result":[{"metric":{"host":"h1"},"values":[[540,"0.5"],[600,"0.5"]]},{"metric":{"host":"h2"},"values":[[540,"1"],[600,"1"]]}]}}"#
        );
        let v = call(false, &[("query", "cpu_usage{host=\"h1\"}"), ("time", "600.5")]).unwrap();
        assert_eq!(v, r#"{"status":"success","data":{"resultType":"vector","result":[{"metric":{"__name__":"cpu_usage","host":"h1"},"value":[600.5,"0.25"]}]}}"#);
        let sc = call(false, &[("query", "1/0"), ("time", "4")]).unwrap();
        assert_eq!(sc, r#"{"status":"success","data":{"resultType":"scalar","result":[4,"+Inf"]}}"#);
        assert!(call(false, &[("query", "-1/0"), ("time", "4")]).unwrap().contains("\"-Inf\""));
        assert!(call(false, &[("query", "0/0"), ("time", "4")]).unwrap().contains("\"NaN\""));
        let raw = call(false, &[("query", "cpu_usage{host=\"h1\"}[30s]"), ("time", "600")]).unwrap();
        assert!(raw.contains(r#""values":[[585,"0.25"],[600,"0.25"]]"#), "{raw}");
        // Default step is 15 s.
        let d = call(true, &[("query", "vector(1)"), ("start", "0"), ("end", "60")]).unwrap();
        assert_eq!(d.matches("\"1\"").count(), 5);
        assert!(call(true, &[("query", "up"), ("start", "0"), ("end", "1000000"), ("step", "1")]).unwrap_err().contains("11,000"));

        let sub_raw = call(false, &[("query", "(cpu_usage{host=\"h1\"} * 2)[2m:1m]"), ("time", "600")]).unwrap();
        assert!(sub_raw.contains(r#""resultType":"matrix""#), "{sub_raw}");
        assert!(sub_raw.contains(r#""values":[[540,"0.5"],[600,"0.5"]]"#), "{sub_raw}");

        for (q, want) in [
            ("up atan2 up", "`atan2`"),
            ("count_values(\"v\", up)", "unsupported aggregation `count_values`"),
            ("rate(up)", "argument 1 must be range vector"),
            ("1 > 2", "bool"),
            ("1 and 2", "instant vector operands"),
            ("up / on(job) 2", "only allowed between instant vectors"),
            ("up / group_left up", "requires `on(...)` or `ignoring(...)`"),
            ("up and on(job) group_left up", "not allowed on set operators"),
            ("up / on(job) group_left(job) up", "must not appear in both"),
            ("rate(up[5m])[10m]", "use `[range:step]`"),
            ("up[5m][10m:1m]", "subquery expects scalar or instant vector"),
            ("up[5m:0s]", "subquery step must be positive"),
            ("up[1y:1s]", "11,000 points per subquery"),
            ("holt_winters(up[5m], 0, 0.5)", "smoothing factor"),
            ("holt_winters(up[5m], 0.5, 1)", "trend factor"),
            ("smooth_exponential(up, 0)", "smoothing factor"),
            ("quantiles(\"\", 0.5, up)", "invalid destination label name"),
            ("up @ 100", "`@`"),
            ("{job=~\".*\"}", "non-empty matcher"),
            ("up{job=~\"a\\\\bc\"}", "unsupported escape"),
            ("sum(up[5m])", "aggregation expects an instant vector"),
        ] {
            let e = call(false, &[("query", q), ("time", "600")]).unwrap_err();
            assert!(e.contains(want), "{q}: {e}");
        }
        assert!(call(true, &[("query", "up[5m]"), ("start", "0"), ("end", "1")]).unwrap_err().contains("range vector"));
        assert!(call(true, &[("query", "up[5m:1m]"), ("start", "0"), ("end", "1")]).unwrap_err().contains("range vector"));
    }

    #[test]
    fn test_regex_subset() {
        let re = |p: &str| Regex::new(p).unwrap();
        assert!(re("(a|b)c").is_match("bc") && !re("(a|b)c").is_match("bcd"));
        assert!(re("a.*z").is_match("a\nz"));
        assert!(re("[^0-9]+\\d{2,3}").is_match("ab12") && !re("[^0-9]+\\d{2,3}").is_match("ab1"));
        assert!(re("(?i)get /a.*").is_match("GET /api"));
        assert!(re("").is_match("") && !re("").is_match("x"));
        assert!(re("(a*)*b").is_match("aaaaaaaaaaaaaaaaaaaaaaaaaaaaab"));
        assert_eq!(re("(\\w+):(?P<port>\\d+)").captures("host:80").unwrap(), vec![Some("host:80".into()), Some("host".into()), Some("80".into())]);
        let r = re("(\\w+):(?P<port>\\d+)");
        assert_eq!(expand("$1-${port}$$", &r, &r.captures("h:9").unwrap()), "h-9$");
        assert!(store_regex_exact("api|web.*") && !store_regex_exact("(api|web)") && !store_regex_exact("a.b"));
    }

    pub(super) fn generic_range(ev: &Eval<'_>, start: i64, end: i64, step: i64) -> Vec<RangeSeries> {
        let mut out: BTreeMap<String, RangeSeries> = BTreeMap::new();
        let mut t = start;
        while t <= end {
            let Value::Vector(values) = ev.eval(&ev.q.expr, t).unwrap() else { panic!("vector expected") };
            for e in values { out.entry(labels_key(&e.labels)).or_insert_with(|| (e.labels, Vec::new())).1.push((t,e.v)); }
            let Some(next) = t.checked_add(step) else { break };
            t = next;
        }
        out.into_values().collect()
    }

    pub(super) fn assert_range_bits(actual: &[RangeSeries], expected: &[RangeSeries]) {
        assert_eq!(actual.len(), expected.len());
        for ((al, av), (el, ev)) in actual.iter().zip(expected) {
            assert_eq!(al, el); assert_eq!(av.len(), ev.len());
            for ((at, av), (et, ev)) in av.iter().zip(ev) { assert_eq!(at, et); assert_eq!(av.to_bits(), ev.to_bits()); }
        }
    }

    #[test]
    fn instant_selector_body_matches_the_evaluator_across_parallel_chunks() {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        let rows: Vec<_> = (0..3000).map(|i| SeriesData {
            labels: lbl(&[("__name__", "up"), ("instance", &format!("n\"{i:04}"))]),
            samples: vec![Sample { t: if i % 7 == 0 { -400_000 } else { 0 },
                v: if i % 5 == 0 { f64::from_bits(STALE_NAN_BITS) } else { i as f64 } }],
        }).collect();
        s.append("t", &rows);
        s.flush("t").unwrap();
        for (source, seconds, len) in [("up", 1, 2057), ("{__name__=~\"up|down\"}", 1, 2057), ("up", 900, 0)] {
            let (q, t) = (parse(source).unwrap(), seconds * 1000);
            // A two-instant fetch reads full windows, independent of latest selection.
            let Value::Vector(expected) = Eval::fetch(&s, "t", &q, t, t + 1).unwrap().eval(&q.expr, t).unwrap() else { panic!() };
            assert_eq!(expected.len(), len);
            let mut body = String::from("{\"status\":\"success\",\"data\":{\"resultType\":\"vector\",\"result\":[");
            for (i, e) in expected.iter().enumerate() {
                if i > 0 { body.push(','); }
                json_metric(&mut body, &e.labels);
                body.push_str(",\"value\":");
                json_sample(&mut body, t, e.v);
                body.push('}');
            }
            body.push_str("]}}");
            let params = HashMap::from([("query".to_string(), source.to_string()), ("time".to_string(), seconds.to_string())]);
            assert_eq!(http_query(&s, "t", false, &params).unwrap(), body);
        }
    }

    #[test]
    fn instant_selection_matches_full_windows_for_expressions_and_offsets() {
        let store = store();
        for source in ["cpu_usage", "sum(cpu_usage)", "avg by (host) (cpu_usage)",
            "count without (host) (cpu_usage)", "max(cpu_usage) - min(cpu_usage)",
            "sum(cpu_usage{host=~\"h[12]\"})", "cpu_usage offset 1m", "cpu_usage offset -1m",
            "sum(rate(http_requests_total[1m]))"] {
            let query = parse(source).unwrap();
            for t in [5_000, 540_000, 600_000, 899_999, 900_000] {
                // A two-instant fetch uses the full-window path. Evaluate it at the first
                // instant to check latest selection and projection against that reference.
                let full = Eval::fetch(&store, "t", &query, t, t + 1).unwrap();
                let expected = generic_range(&full, t, t, 1);
                let actual = eval_range(&store, "t", &query, t, t, 1).unwrap();
                assert_range_bits(&actual, &expected);
            }
        }
    }

    #[test]
    fn prepared_selector_aggregates_match_generic_staleness_nan_offsets_and_groups() {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 1 << 20);
        let bits = [0.0f64.to_bits(), (-0.0f64).to_bits(), 0x7ff8_0000_0000_0123,
            f64::INFINITY.to_bits(), f64::NEG_INFINITY.to_bits(), STALE_NAN_BITS,
            3.25f64.to_bits(), (-7.5f64).to_bits()];
        let times = [-600_000, -60_000, 0, 60_000, 120_000, 360_000, 660_000];
        let input: Vec<_> = (0..8).map(|i| {
            let mut labels = vec![("__name__".into(), format!("edge_{}", i % 2)),
                ("instance".into(), if i == 6 { "skip".into() } else { i.to_string() })];
            if i != 7 { labels.push(("job".into(), format!("j{}", i % 3))); }
            labels.sort();
            SeriesData { labels, samples: times.iter().enumerate().filter(|(j, _)| (j+i)%5 != 0)
                .map(|(j,&t)| Sample { t, v: f64::from_bits(bits[(i+j)%bits.len()]) }).collect() }
        }).collect();
        s.append("t", &input);
        let mut cases = Vec::new();
        for source in [
            "sum(edge_0)", "avg by (job) (edge_0 offset 1m)",
            "min without (instance) ({__name__=~\"edge_.+\",instance!=\"skip\"})",
            "max by (__name__, job) ({__name__=~\"edge_.+\"})",
            "count by (job) (edge_0{instance!=\"skip\"})",
        ] {
            let q = parse(source).unwrap();
            let expected = {
                let ev = Eval::fetch(&s, "t", &q, 0, 720_000).unwrap();
                let expected = generic_range(&ev, 0, 720_000, 60_000);
                assert_range_bits(&aggregate_selector_range(&ev, 0, 720_000, 60_000).unwrap().unwrap(), &expected);
                expected
            };
            cases.push((q, expected));
        }
        // Compare the on-disk label projection with the full-label head evaluation.
        s.flush("t").unwrap();
        for (q, expected) in cases {
            assert_range_bits(&eval_range(&s, "t", &q, 0, 720_000, 60_000).unwrap(), &expected);
        }
        for source in ["sum(rate(edge_0[1m]))", "topk(2, edge_0)", "group(edge_0)", "sum(edge_0 + 1)"] {
            let q = parse(source).unwrap();
            let ev = Eval::fetch(&s,"t",&q,0,720_000).unwrap();
            assert!(aggregate_selector_range(&ev,0,720_000,60_000).unwrap().is_none());
            assert_range_bits(&eval_range(&s,"t",&q,0,720_000,60_000).unwrap(), &generic_range(&ev,0,720_000,60_000));
        }
    }

    #[test]
    fn range_steps_reject_nonpositive_and_stop_at_timestamp_limit() {
        let s = MetricsStore::new(MemBucket::new(),EngineConfig::default(),1 << 20);
        s.append("t", &[SeriesData { labels: lbl(&[("__name__","edge")]), samples: vec![
            Sample { t: i64::MAX-1, v: 1. }, Sample { t: i64::MAX, v: 2. },
        ] }]);
        for source in ["sum(edge)", "edge", "1"] {
            let q = parse(source).unwrap();
            for step in [0, -1] { assert!(eval_range(&s,"t",&q,0,1,step).is_err()); }
            let result = eval_range(&s,"t",&q,i64::MAX-1,i64::MAX,1).unwrap();
            assert_eq!(result.len(),1); assert_eq!(result[0].1.len(),2);
            assert_eq!(result[0].1[1].0,i64::MAX);
        }
    }

    #[test]
    fn vector_matching_and_set_operators() {
        let s = store();
        // Add metadata series to exercise group_left/group_right label inclusion.
        s.append("t", &[
            SeriesData { labels: lbl(&[("__name__", "host_info"), ("host", "h1"), ("role", "db")]), samples: vec![Sample { t: 600_000, v: 2.0 }] },
            SeriesData { labels: lbl(&[("__name__", "host_info"), ("host", "h2"), ("role", "app")]), samples: vec![Sample { t: 600_000, v: 4.0 }] },
            SeriesData { labels: lbl(&[("__name__", "svc_budget"), ("service", "api"), ("tier", "gold")]), samples: vec![Sample { t: 600_000, v: 3.0 }] },
            SeriesData { labels: lbl(&[("__name__", "svc_budget"), ("service", "web"), ("tier", "silver")]), samples: vec![Sample { t: 600_000, v: 1.0 }] },
        ]);

        // Set operators: and, unless, or + precedence (`and` binds tighter than `or`).
        assert_vals(
            &at(&s, "cpu_usage and on(host) host_info", 600),
            &[(&[("__name__", "cpu_usage"), ("host", "h1")], 0.25), (&[("__name__", "cpu_usage"), ("host", "h2")], 0.5)],
        );
        assert_vals(
            &at(&s, "cpu_usage unless on(host) host_info", 600),
            &[(&[("__name__", "cpu_usage"), ("host", "h3")], 0.75)],
        );
        assert_vals(
            &at(&s, "cpu_usage{host=\"h1\"} or cpu_usage{host=\"h2\"} and on(host) host_info{role=\"db\"}", 600),
            &[(&[("__name__", "cpu_usage"), ("host", "h1")], 0.25)],
        );
        assert_vals(
            &at(&s, "cpu_usage{host=\"h1\"} or cpu_usage{host=\"h3\"}", 600),
            &[(&[("__name__", "cpu_usage"), ("host", "h1")], 0.25), (&[("__name__", "cpu_usage"), ("host", "h3")], 0.75)],
        );

        // One-to-one with `on` drops non-matching labels; `ignoring` drops ignored labels.
        assert_vals(
            &at(&s, "cpu_usage * on(host) host_info", 600),
            &[(&[("host", "h1")], 0.5), (&[("host", "h2")], 2.0)],
        );
        assert_vals(
            &at(&s, "cpu_usage + ignoring(role) host_info", 600),
            &[(&[("host", "h1")], 2.25), (&[("host", "h2")], 4.5)],
        );

        // Many-to-one (`group_left`) with peer normalization and extra label inclusion.
        assert_vals(
            &at(&s, "rate(http_requests_total[1m]) / on(service) group_left() avg by (service) (rate(http_requests_total[1m]))", 600),
            &[
                (&[("instance", "a"), ("service", "api")], 1.0 / 1.5),
                (&[("instance", "b"), ("service", "api")], 2.0 / 1.5),
                (&[("instance", "c"), ("service", "web")], 1.0),
            ],
        );
        assert_vals(
            &at(&s, "rate(http_requests_total[1m]) / on(service) group_left(tier) svc_budget", 600),
            &[
                (&[("instance", "a"), ("service", "api"), ("tier", "gold")], 1.0 / 3.0),
                (&[("instance", "b"), ("service", "api"), ("tier", "gold")], 2.0 / 3.0),
                (&[("instance", "c"), ("service", "web"), ("tier", "silver")], 0.5),
            ],
        );

        // One-to-many (`group_right`) preserves operand order (`lhs / rhs`) and takes rhs labels + included lhs labels.
        assert_vals(
            &at(&s, "svc_budget / on(service) group_right(tier) rate(http_requests_total[1m])", 600),
            &[
                (&[("instance", "a"), ("service", "api"), ("tier", "gold")], 3.0),
                (&[("instance", "b"), ("service", "api"), ("tier", "gold")], 1.5),
                (&[("instance", "c"), ("service", "web"), ("tier", "silver")], 2.0),
            ],
        );
        assert_vals(
            &at(&s, "svc_budget > on(service) group_right(tier) rate(http_requests_total[1m])", 600),
            &[
                (&[("instance", "a"), ("service", "api"), ("tier", "gold")], 3.0),
                (&[("instance", "b"), ("service", "api"), ("tier", "gold")], 3.0),
                (&[("instance", "c"), ("service", "web"), ("tier", "silver")], 1.0),
            ],
        );

        // Duplicate match keys on the "one" side fail explicitly.
        let err = eval_range(&s, "t", &parse("svc_budget / on(service) group_left() http_requests_total").unwrap(), 600_000, 600_000, 1000).unwrap_err();
        assert!(err.contains("duplicate series"), "{err}");
    }

    #[test]
    fn subqueries_and_expression_offsets() {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        // Ramp series: value = t_minutes (0 at 0s, 1 at 60s, ..., 10 at 600s).
        let samples: Vec<Sample> = (0..=40).map(|i| Sample { t: i * 15_000, v: (i as f64) * 0.25 }).collect();
        s.append("t", &[SeriesData { labels: lbl(&[("__name__", "ramp"), ("host", "h1")]), samples }]);
        s.flush("t").unwrap();

        // Subquery alignment: at t=605s with [3m:1m], aligned points in (425s, 605s] are 480s(8), 540s(9), 600s(10).
        assert_vals(&at(&s, "avg_over_time(ramp[3m:1m])", 605), &[(&[("host", "h1")], 9.0)]);
        assert_vals(&at(&s, "count_over_time(ramp[3m:1m])", 605), &[(&[("host", "h1")], 3.0)]);
        assert_vals(&at(&s, "mad_over_time(ramp[3m:1m])", 605), &[(&[("host", "h1")], 1.0)]);

        // Expression offset on compound expressions and subqueries.
        assert_vals(&at(&s, "(ramp * 2) offset 2m", 600), &[(&[("host", "h1")], 16.0)]);
        assert_vals(&at(&s, "avg_over_time(ramp[3m:1m] offset 2m)", 600), &[(&[("host", "h1")], 7.0)]);
        assert_vals(&at(&s, "avg_over_time(ramp[3m:1m]) offset 2m", 600), &[(&[("host", "h1")], 7.0)]);
        assert_vals(&at(&s, "(ramp) offset -1m", 540), &[(&[("__name__", "ramp"), ("host", "h1")], 10.0)]);

        // Subquery over a rate() over a range query with default step `[2m:]` (inherits outer step 60s).
        let base = store();
        let r = range(&base, "avg_over_time(rate(http_requests_total{instance=\"b\"}[1m])[2m:])", 300, 600, 60);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].1.len(), 6);
        assert!(r[0].1.iter().all(|&(_, v)| (v - 2.0).abs() < 1e-9), "{r:?}");

        // Nested subqueries.
        assert_vals(&at(&s, "max_over_time(avg_over_time(ramp[2m:1m])[4m:2m])", 600), &[(&[("host", "h1")], 9.5)]);

        // head_selections propagates subquery range and expression offset and disables `latest`.
        let q = parse("avg_over_time(ramp[3m:1m] offset 2m)").unwrap();
        let sels = q.head_selections(Some((600_000, 600_000)));
        assert_eq!(sels.len(), 1);
        assert!(!sels[0].latest);
        assert_eq!(sels[0].max_t, 480_000);
        assert!(sels[0].min_t <= 60_001, "min_t={}", sels[0].min_t);

        // Bounded memory under tight budget releases cleanly on subquery exhaustion.
        let cfg = EngineConfig::default().with_resource_limits(crate::resources::ResourceLimits {
            memory_bytes: 16 << 10, ..Default::default()
        });
        let resources = cfg.resources.clone();
        let tiny = MetricsStore::new(MemBucket::new(), cfg, 0);
        tiny.append("t", &[SeriesData { labels: lbl(&[("__name__", "m"), ("id", "1")]), samples: vec![Sample { t: 0, v: 1.0 }] }]);
        let params = HashMap::from([("query".into(), "avg_over_time(m[1h:1s])".into()), ("time".into(), "100".into())]);
        assert!(http_query(&tiny, "t", false, &params).unwrap_err().starts_with("resource exhausted:"));
        drop(tiny);
        assert_eq!(resources.memory().used(), 0);
    }

    #[test]
    fn promql_and_metricsql_statistical_aggregations() {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        let mk = |name: &str, svc: &str, inst: &str, v: f64| SeriesData {
            labels: lbl(&[("__name__", name), ("svc", svc), ("inst", inst)]),
            samples: vec![Sample { t: 600_000, v }],
        };
        // Normal cohort + one clear outlier in svc="a"; flat baseline + single spike in svc="b".
        s.append("t", &[
            mk("lat", "a", "1", 10.0), mk("lat", "a", "2", 11.0), mk("lat", "a", "3", 9.0),
            mk("lat", "a", "4", 10.5), mk("lat", "a", "5", 9.5), mk("lat", "a", "6", 40.0),
            mk("lat", "b", "1", 5.0), mk("lat", "b", "2", 5.0), mk("lat", "b", "3", 5.0),
            mk("lat", "b", "4", 5.0), mk("lat", "b", "5", 50.0),
            mk("shifted", "c", "1", 1e9 + 1.0), mk("shifted", "c", "2", 1e9 + 2.0), mk("shifted", "c", "3", 1e9 + 3.0),
            mk("flat", "d", "1", 7.0), mk("flat", "d", "2", 7.0),
        ]);
        s.flush("t").unwrap();

        // Numerically stable stddev / stdvar on large shifted values (exact pop var = 2/3).
        assert_vals(&at(&s, "stdvar(shifted)", 600), &[(&[], 2.0 / 3.0)]);
        assert_vals(&at(&s, "stddev(shifted)", 600), &[(&[], (2.0_f64 / 3.0).sqrt())]);

        // quantile & median with by/without (prefix and postfix).
        assert_vals(&at(&s, "median by (svc) (lat)", 600), &[(&[("svc", "a")], 10.25), (&[("svc", "b")], 5.0)]);
        assert_vals(&at(&s, "quantile(0.5, lat) by (svc)", 600), &[(&[("svc", "a")], 10.25), (&[("svc", "b")], 5.0)]);
        assert_vals(&at(&s, "quantile(0.25, lat{svc=\"a\"})", 600), &[(&[], 9.625)]);
        assert!(at(&s, "quantile(-0.1, lat)", 600)[0].1.is_infinite() && at(&s, "quantile(-0.1, lat)", 600)[0].1 < 0.0);
        assert!(at(&s, "quantile(1.1, lat)", 600)[0].1.is_infinite() && at(&s, "quantile(1.1, lat)", 600)[0].1 > 0.0);

        // zscore: constant cohort yields 0 (not NaN); shifted cohort yields -sqrt(1.5), 0, +sqrt(1.5).
        assert_vals(&at(&s, "zscore(flat)", 600), &[(&[("inst", "1"), ("svc", "d")], 0.0), (&[("inst", "2"), ("svc", "d")], 0.0)]);
        let z = 1.0 / (2.0_f64 / 3.0).sqrt();
        assert_vals(
            &at(&s, "zscore(shifted) by (svc)", 600),
            &[
                (&[("inst", "1"), ("svc", "c")], -z),
                (&[("inst", "2"), ("svc", "c")], 0.0),
                (&[("inst", "3"), ("svc", "c")], z),
            ],
        );

        // outliers_mad & outliers_iqr catch the outlier in both noisy and flat-baseline cohorts, keeping original labels.
        assert_vals(
            &at(&s, "outliers_mad(3, lat) by (svc)", 600),
            &[
                (&[("__name__", "lat"), ("inst", "6"), ("svc", "a")], 40.0),
                (&[("__name__", "lat"), ("inst", "5"), ("svc", "b")], 50.0),
            ],
        );
        assert_vals(
            &at(&s, "outliers_iqr(1.5, lat) by (svc)", 600),
            &[
                (&[("__name__", "lat"), ("inst", "6"), ("svc", "a")], 40.0),
                (&[("__name__", "lat"), ("inst", "5"), ("svc", "b")], 50.0),
            ],
        );

        // quantiles multi-output aggregation.
        assert_vals(
            &at(&s, "quantiles(\"q\", 0.5, 1, lat{svc=\"b\"}) by (svc)", 600),
            &[(&[("q", "0.5"), ("svc", "b")], 5.0), (&[("q", "1"), ("svc", "b")], 50.0)],
        );
    }

    #[test]
    fn promql_and_metricsql_range_functions() {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        // [1, 1, 2, 2, 4, 6, 9] at t=10..=70s -> median=2, MAD=median([1,1,0,0,2,4,7])=1.
        let mad_samples: Vec<Sample> = [1., 1., 2., 2., 4., 6., 9.].iter().enumerate()
            .map(|(i, &v)| Sample { t: (i as i64 + 1) * 10_000, v }).collect();
        // Linear ramp y(t_s) = 10 + 2 * t_s at t=10, 20, 30, 40s -> predict_linear(+60s at t=40s) = 10 + 2*100 = 210.
        let lin_samples: Vec<Sample> = (1..=4).map(|i| Sample { t: i * 10_000, v: 10.0 + 2.0 * (i * 10) as f64 }).collect();
        // Counter with 2 resets and 4 value changes (two consecutive NaNs do not count as a change).
        let flappy: Vec<Sample> = [(10, 5.), (20, 5.), (30, 10.), (40, 2.), (50, 8.), (60, 1.), (70, f64::NAN), (80, f64::NAN)]
            .into_iter().map(|(s, v)| Sample { t: s * 1000, v }).collect();
        // Constant series for zscore_over_time == 0.
        let flat: Vec<Sample> = (1..=4).map(|i| Sample { t: i * 10_000, v: 42.0 }).collect();
        s.append("t", &[
            SeriesData { labels: lbl(&[("__name__", "m"), ("k", "mad")]), samples: mad_samples },
            SeriesData { labels: lbl(&[("__name__", "m"), ("k", "lin")]), samples: lin_samples },
            SeriesData { labels: lbl(&[("__name__", "m"), ("k", "flap")]), samples: flappy },
            SeriesData { labels: lbl(&[("__name__", "m"), ("k", "flat")]), samples: flat },
        ]);
        s.flush("t").unwrap();

        assert_vals(&at(&s, "mad_over_time(m{k=\"mad\"}[2m])", 70), &[(&[("k", "mad")], 1.0)]);
        assert_vals(&at(&s, "median_over_time(m{k=\"mad\"}[2m])", 70), &[(&[("k", "mad")], 2.0)]);
        assert_vals(&at(&s, "quantile_over_time(0.5, m{k=\"mad\"}[2m])", 70), &[(&[("k", "mad")], 2.0)]);
        assert_vals(
            &at(&s, "quantiles_over_time(\"q\", 0, 0.5, 1, m{k=\"mad\"}[2m])", 70),
            &[(&[("k", "mad"), ("q", "0")], 1.0), (&[("k", "mad"), ("q", "0.5")], 2.0), (&[("k", "mad"), ("q", "1")], 9.0)],
        );
        assert_vals(&at(&s, "predict_linear(m{k=\"lin\"}[1m], 60)", 40), &[(&[("k", "lin")], 210.0)]);
        assert_vals(&at(&s, "changes(m{k=\"flap\"}[2m])", 80), &[(&[("k", "flap")], 5.0)]);
        assert_vals(&at(&s, "resets(m{k=\"flap\"}[2m])", 80), &[(&[("k", "flap")], 2.0)]);
        assert_vals(&at(&s, "zscore_over_time(m{k=\"flat\"}[1m])", 40), &[(&[("k", "flat")], 0.0)]);
        assert_vals(&at(&s, "share_gt_over_time(m{k=\"mad\"}[2m], 2)", 70), &[(&[("k", "mad")], 3.0 / 7.0)]);
        assert_vals(&at(&s, "share_le_over_time(m{k=\"mad\"}[2m], 2)", 70), &[(&[("k", "mad")], 4.0 / 7.0)]);

        // holt_winters == double_exponential_smoothing on exact ramp: exact linear ramp tracks perfectly!
        assert_vals(&at(&s, "holt_winters(m{k=\"lin\"}[1m], 0.5, 0.5)", 40), &[(&[("k", "lin")], 90.0)]);
        assert_vals(&at(&s, "double_exponential_smoothing(m{k=\"lin\"}[1m], 0.5, 0.5)", 40), &[(&[("k", "lin")], 90.0)]);

        // Verify prepared_range matches generic_range bit-for-bit for new single-arg range functions.
        for src in [
            "sum(mad_over_time(m{k=\"mad\"}[40s]))",
            "avg(median_over_time(m{k=\"mad\"}[40s]))",
            "max(zscore_over_time(m{k=\"mad\"}[40s]))",
            "sum(changes(m{k=\"flap\"}[40s]))",
            "sum(resets(m{k=\"flap\"}[40s]))",
        ] {
            let q = parse(src).unwrap();
            let ev = Eval::fetch(&s, "t", &q, 10_000, 80_000).unwrap();
            let expected = generic_range(&ev, 10_000, 80_000, 10_000);
            let actual = prepared_range::evaluate(&s, "t", &q, 10_000, 80_000, 10_000, &s.query_memory()).unwrap().unwrap();
            assert_range_bits(&actual, &expected);
        }
    }

    #[test]
    fn metricsql_range_transforms() {
        let s = MetricsStore::new(MemBucket::new(), EngineConfig::default(), 4 << 20);
        // Points at 0s, 60s, 120s, 180s with values 10, 20, 30, 40.
        let samples = vec![
            Sample { t: 0, v: 10.0 },
            Sample { t: 60_000, v: 20.0 },
            Sample { t: 120_000, v: 30.0 },
            Sample { t: 180_000, v: 40.0 },
        ];
        s.append("t", &[SeriesData { labels: lbl(&[("__name__", "val"), ("h", "1")]), samples }]);
        s.flush("t").unwrap();

        let vals = |q: &str| -> Vec<f64> {
            let r = range(&s, q, 0, 180, 60);
            assert_eq!(r.len(), 1, "{q}");
            r[0].1.iter().map(|&(_, v)| v).collect()
        };
        let approx = |a: &[f64], b: &[f64]| {
            assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
            for (x, y) in a.iter().zip(b) { assert!((x - y).abs() < 1e-9, "{a:?} vs {b:?}"); }
        };

        approx(&vals("smooth_exponential(val, 0.5)"), &[10.0, 15.0, 22.5, 31.25]);
        approx(&vals("smooth_exponential(val, 1)"), &[10.0, 20.0, 30.0, 40.0]);
        approx(&vals("range_avg(val)"), &[25.0, 25.0, 25.0, 25.0]);
        approx(&vals("range_min(val)"), &[10.0, 10.0, 10.0, 10.0]);
        approx(&vals("range_max(val)"), &[40.0, 40.0, 40.0, 40.0]);
        approx(&vals("range_median(val)"), &[25.0, 25.0, 25.0, 25.0]);
        approx(&vals("range_quantile(0.75, val)"), &[32.5, 32.5, 32.5, 32.5]);
        let sd = 125.0_f64.sqrt();
        approx(&vals("range_stddev(val)"), &[sd, sd, sd, sd]);
        // Composable inside arithmetic expressions (O(T), evaluated once).
        approx(&vals("val - range_avg(val)"), &[-15.0, -5.0, 5.0, 15.0]);
        approx(&vals("running_sum(val)"), &[10.0, 30.0, 60.0, 100.0]);
        approx(&vals("running_avg(val)"), &[10.0, 15.0, 20.0, 25.0]);
        approx(&vals("running_min(val)"), &[10.0, 10.0, 10.0, 10.0]);
        approx(&vals("running_max(val)"), &[10.0, 20.0, 30.0, 40.0]);

        // Nested inside a subquery: (0, 180] has 60(20), 120(30), 180(40) -> 32.5; (-60, 180] includes 0(10) -> 31.25.
        assert_vals(&at(&s, "max_over_time(smooth_exponential(val, 0.5)[3m:1m])", 180), &[(&[("h", "1")], 32.5)]);
        assert_vals(&at(&s, "max_over_time(smooth_exponential(val, 0.5)[4m:1m])", 180), &[(&[("h", "1")], 31.25)]);
        // Instant query single-point behavior.
        assert_vals(&at(&s, "range_avg(val)", 180), &[(&[("h", "1")], 40.0)]);
    }

}
