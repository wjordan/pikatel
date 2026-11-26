//! Codec-profile lifecycle: a tenant's profile is trained once it holds enough data, stored
//! content-addressed, named by a `current` pointer, and retrained on top of itself when
//! compactions report too many `_msg` rows outside its plan.
//!
//! Profiles are immutable and addressed by their byte hash. The `current` pointer selects
//! the model; compaction reports the fit used to decide when to retrain.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

const TRAIN_MAX_ROWS: usize = 1 << 17;
use super::rows::{parse_manifest, tenant_prefix};
use super::{decode_block_rows, ingest_raw::WrittenObjMeta, parse_json_val, TslogObject, BlockDecoder};
use crate::digest::sha256_hex;
use crate::storage::{ObjectStore, StoreError};

pub use super::object_write::PlanFit;

pub const CODEC_DIR: &str = "_codec/v1";
const MAX_PROFILE: usize = 4 << 20;
/// Fewer tried rows than this never trigger a retrain.
pub use super::training_policy::MIN_FIT_ROWS;

/// The tenant's `current` pointer. `at` is when it was set (unix ms).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Current {
    pub hash: String,
    pub at_ms: i64,
    /// The profile format's edition.
    pub edition: u16,
    /// What the profile was trained from; zero when set by hand.
    pub objects: u64,
    pub sample_bytes: u64,
    pub rows: u64,
}

impl Current {
    fn to_json(&self) -> String {
        format!(
            "{{\"hash\":\"{}\",\"at\":{},\"edition\":{},\"objects\":{},\"sample_bytes\":{},\"rows\":{}}}",
            self.hash, self.at_ms, self.edition, self.objects, self.sample_bytes, self.rows
        )
    }

    /// None when malformed.
    fn parse(data: &[u8]) -> Option<Current> {
        let v = parse_json_val(data, &mut 0).ok()?;
        let o = v.as_obj()?;
        let hash = o.get("hash")?.as_str()?.to_string();
        if !valid_hash(&hash) {
            return None;
        }
        let num = |k: &str| o.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
        Some(Current {
            hash,
            at_ms: o.get("at").and_then(|v| v.as_i64()).unwrap_or(0),
            edition: num("edition") as u16,
            objects: num("objects"),
            sample_bytes: num("sample_bytes"),
            rows: num("rows"),
        })
    }
}

fn valid_hash(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

/// The profile's edition, after validating it with its codec.
fn profile_edition(bytes: &[u8]) -> Result<u16, String> {
    if bytes.len() > MAX_PROFILE {
        return Err(format!("profile exceeds {MAX_PROFILE} bytes"));
    }
    zform::Profile::from_bytes(bytes, &zform::DecodeBudget::default()).map_err(|e| e.to_string())?;
    Ok(1)
}

fn not_found(e: &StoreError) -> bool {
    matches!(e, StoreError::NotFound(_))
}

/// Profiles under `{root}/{tenant}/_codec/v1/` in a bucket.
pub struct ProfileStore<'a> {
    pub store: &'a dyn ObjectStore,
    pub root: String,
}

impl<'a> ProfileStore<'a> {
    pub fn new(store: &'a dyn ObjectStore, root: &str) -> Self {
        ProfileStore { store, root: root.to_string() }
    }

    fn dir(&self, tenant: &str) -> String {
        format!("{}/{CODEC_DIR}/", tenant_prefix(&self.root, tenant))
    }

    pub fn profile_key(&self, tenant: &str, hash: &str) -> String {
        self.dir(tenant) + hash
    }

    pub fn current_key(&self, tenant: &str) -> String {
        self.dir(tenant) + "current"
    }

    /// Stores validated profile bytes under their hash. The key names its content, so a PUT
    /// over one already there changes nothing, and costs no more than asking first.
    pub fn put_profile(&self, tenant: &str, bytes: &[u8]) -> Result<String, String> {
        profile_edition(bytes)?;
        let hash = sha256_hex(bytes);
        self.store.put(&self.profile_key(tenant, &hash), bytes).map_err(|e| e.to_string())?;
        Ok(hash)
    }

    /// The profile's bytes; None when missing or failing its hash.
    pub fn load_profile(&self, tenant: &str, hash: &str) -> Result<Option<Vec<u8>>, String> {
        match self.store.get(&self.profile_key(tenant, hash)) {
            Ok(b) if sha256_hex(&b) == hash && profile_edition(&b).is_ok() => Ok(Some(b)),
            Ok(_) => Ok(None),
            Err(e) if not_found(&e) => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    }

    /// The current pointer and its profile's bytes; None when either is missing or malformed.
    pub fn load_current(&self, tenant: &str) -> Result<Option<(Current, Vec<u8>)>, String> {
        let data = match self.store.get(&self.current_key(tenant)) {
            Ok(d) => d,
            Err(e) if not_found(&e) => return Ok(None),
            Err(e) => return Err(e.to_string()),
        };
        let Some(cur) = Current::parse(&data) else { return Ok(None) };
        Ok(self.load_profile(tenant, &cur.hash)?.map(|b| (cur, b)))
    }

    /// Points the tenant at `cur.hash`, which must already be stored.
    pub fn set_current(&self, tenant: &str, cur: &Current) -> Result<(), String> {
        if !valid_hash(&cur.hash) || self.load_profile(tenant, &cur.hash)?.is_none() {
            return Err(format!("no profile {} for tenant {tenant}", cur.hash));
        }
        self.point_current(tenant, cur)
    }

    fn point_current(&self, tenant: &str, cur: &Current) -> Result<(), String> {
        self.store.put(&self.current_key(tenant), cur.to_json().as_bytes()).map_err(|e| e.to_string())
    }

    /// Stored profile hashes, sorted.
    pub fn list_profiles(&self, tenant: &str) -> Result<Vec<String>, String> {
        let dir = self.dir(tenant);
        let mut out: Vec<String> = self
            .store
            .list(&dir)
            .map_err(|e| e.to_string())?
            .into_iter()
            .filter_map(|o| o.key.strip_prefix(&dir).filter(|h| valid_hash(h)).map(str::to_string))
            .collect();
        out.sort();
        Ok(out)
    }
}

// ---- Policy -----------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct TrainPolicy {
    /// Uncompressed bytes (`ObjMeta::raw_or_size`, the `_msg` bytes for logs) a tenant's live
    /// objects need before its first profile. Measured raw so the threshold does not move with the
    /// stage-1 compression ratio (9x for GH Archive): 256 MiB is about half an hour of GH Archive.
    pub min_live_bytes: u64,
    /// Stored object bytes sampled per training (GETs and decode): 64 MiB of GH Archive raw
    /// objects is about 150k rows, past `TRAIN_MAX_ROWS`.
    pub sample_bytes: u64,
    /// Residual `_msg` share (rows or bytes) above which the profile is retrained.
    pub residual_retrain: f64,
    /// No retrain sooner than this after the profile was set, nor after the last attempt.
    pub min_interval: Duration,
}

impl Default for TrainPolicy {
    fn default() -> Self {
        TrainPolicy {
            min_live_bytes: 256 << 20,
            sample_bytes: 64 << 20,
            residual_retrain: super::training_policy::DEFAULT_RESIDUAL_RETRAIN,
            min_interval: Duration::from_secs(3600),
        }
    }
}

/// What the writer knows about a tenant when deciding whether to train. The compactor fills it.
#[derive(Clone, Debug, Default)]
pub struct TenantCodecStats {
    /// Bytes of the tenant's live objects in this writer's manifest.
    pub live_bytes: u64,
    /// Age of the current pointer's `at`; None when the tenant has no profile.
    pub profile_age: Option<Duration>,
    /// Since this process last tried to train the tenant; None when it has not.
    pub since_attempt: Option<Duration>,
    /// `CompactReport::fit` summed over compactions under the current profile, reset when the
    /// profile changes or a training is attempted.
    pub fit: PlanFit,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    None,
    Initial,
    Retrain { reason: String },
}

pub fn train_due(stats: &TenantCodecStats, policy: &TrainPolicy) -> Decision {
    if stats.since_attempt.is_some_and(|d| d < policy.min_interval) {
        return Decision::None;
    }
    match stats.profile_age {
        None if stats.live_bytes >= policy.min_live_bytes => Decision::Initial,
        None => Decision::None,
        Some(age) if age < policy.min_interval => Decision::None,
        Some(_) => {
            if fit_drifted(&stats.fit, policy) {
                Decision::Retrain {
                    reason: format!(
                        "residual {:.1}% of {} _msg rows over {:.1}%",
                        stats.fit.residual_rate() * 100.0,
                        stats.fit.rows,
                        policy.residual_retrain * 100.0
                    ),
                }
            } else {
                Decision::None
            }
        }
    }
}

fn fit_drifted(fit: &PlanFit, policy: &TrainPolicy) -> bool {
    fit.rows >= MIN_FIT_ROWS && fit.residual_rate() > policy.residual_retrain
}

// ---- Sampling and training --------------------------------------------------

/// Object keys covering up to `budget` bytes across the objects' time range:
/// every k-th object by max_t from the newest, k spreading the budget over the total; objects that
/// would overrun the budget are skipped.
pub fn sample_objects(objs: &[WrittenObjMeta], budget: u64) -> Vec<String> {
    let mut objs: Vec<&WrittenObjMeta> = objs.iter().collect();
    objs.sort_by(|a, b| b.max_t.cmp(&a.max_t));
    let total: u64 = objs.iter().map(|o| o.size).sum();
    let k = if budget > 0 && total > budget { total.div_ceil(budget) as usize } else { 1 };
    let mut left = budget;
    let mut out = Vec::new();
    for o in objs.iter().step_by(k) {
        if o.size > 0 && o.size <= left {
            out.push(o.key.clone());
            left -= o.size;
        }
    }
    out
}

pub struct TrainedProfile {
    pub bytes: Vec<u8>,
    /// Sampled `_msg` rows the trainer saw.
    pub rows: u64,
    /// The prior's own bytes: nothing to publish.
    pub unchanged: bool,
}

/// Samples complete messages across each object and delegates model training to zform.
/// Length framing preserves embedded newlines and binary bytes in a message.
pub fn train_tenant(
    store: &dyn ObjectStore,
    sample_keys: &[String],
    prior: Option<&[u8]>,
    max_rows: usize,
) -> Result<Option<TrainedProfile>, String> {
    if max_rows == 0 { return Err("max_rows must be positive".into()); }
    let opts = zform::TrainOptions { max_sample_rows: max_rows, framing: zform::FramingSpec::LengthU32Le, ..Default::default() };
    train_sample(store, sample_keys, prior, &opts)
}

/// Sample objects fetched at once; each is held whole until sampled.
const TRAIN_READ_AHEAD: usize = 4;

fn train_sample(
    store: &dyn ObjectStore,
    sample_keys: &[String],
    prior: Option<&[u8]>,
    opts: &zform::TrainOptions,
) -> Result<Option<TrainedProfile>, String> {
    let (sample, count) = collect_sample(store, sample_keys, opts.max_sample_rows, opts.max_sample_bytes)?;
    train_collected(&sample, count, prior, opts)
}

fn train_collected(sample: &[u8], count: usize, prior: Option<&[u8]>, opts: &zform::TrainOptions) -> Result<Option<TrainedProfile>, String> {
    if count == 0 { return Ok(None); }
    let prior_model = prior.map(|p| zform::Profile::from_bytes(p, &zform::DecodeBudget::default())).transpose().map_err(|e| e.to_string())?;
    let profile = zform::train(sample, opts, prior_model.as_ref()).map_err(|e| e.to_string())?;
    let unchanged = prior.is_some_and(|p| p == profile.bytes);
    Ok(Some(TrainedProfile { bytes: profile.bytes, rows: count as u64, unchanged }))
}

/// Up to `max_rows` `_msg` values spread across `sample_keys`, length-framed, and their count.
fn collect_sample(store: &dyn ObjectStore, sample_keys: &[String], max_rows: usize, max_bytes: usize) -> Result<(Vec<u8>, usize), String> {
    let (mut sample, mut count) = (Vec::new(), 0);
    let mut zdec = BlockDecoder::new();
    std::thread::scope(|s| -> Result<(), String> {
        // Objects fetched ahead of the one being sampled: a fetch mostly waits on the store.
        let mut ahead = std::collections::VecDeque::new();
        let mut fetch = sample_keys.iter().map(|key| s.spawn(move || store.get(key).map_err(|e| format!("{key}: {e}"))));
        for i in 0..sample_keys.len() {
            if count == max_rows { break; }
            ahead.extend(fetch.by_ref().take(TRAIN_READ_AHEAD - ahead.len()));
            let data = ahead.pop_front().expect("one fetch per key").join().map_err(|_| "training sample read panicked")??;
            let share = (max_rows - count).div_ceil(sample_keys.len() - i);
            // Reserve a byte share for every object and block; filling the budget from the first
            // object's head trains a valid model that stores later schemas as opaque text.
            let object_end = sample.len() + (max_bytes - sample.len()) / (sample_keys.len() - i);
            let mut obj = TslogObject::open(&data, &mut zdec)?;
            let total: usize = obj.entries.iter().map(|e| e.count).sum();
            let stride = total.div_ceil(share).max(1);
            let mut first = 0usize;
            for b in 0..obj.entries.len() {
                let rows = obj.entries[b].count;
                let sel: Vec<usize> = (first.next_multiple_of(stride)..first + rows).step_by(stride).map(|r| r - first).collect();
                first += rows;
                if sel.is_empty() { continue; }
                let (_, messages, _) = decode_block_rows(&mut obj, b, Some(&sel), Some(&["_msg"]), &mut zdec)?;
                let budget = (object_end - sample.len()) / (obj.entries.len() - b);
                count += sample_messages(&messages, &mut sample, budget, max_rows - count);
            }
        }
        Ok(())
    })?;
    Ok((sample, count))
}

fn sample_messages(messages: &[Vec<u8>], sample: &mut Vec<u8>, budget: usize, max_rows: usize) -> usize {
    if budget == 0 || max_rows == 0 { return 0; }
    let bytes: usize = messages.iter().map(|m| m.len() + 4).sum();
    let stride = bytes.div_ceil(budget).max(messages.len().div_ceil(max_rows)).max(1);
    let end = sample.len() + budget;
    let mut count = 0;
    for msg in messages.iter().step_by(stride) {
        if sample.len() + msg.len() + 4 > end { continue; }
        sample.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        sample.extend_from_slice(msg);
        count += 1;
    }
    count
}

/// Samples `live`, trains on top of the current profile, and publishes the result as current.
/// None when the sample is empty or the prior came back unchanged.
/// Trains from `live` starting from `prior`, the current profile's bytes, and publishes the
/// result when it differs.
pub fn train_and_publish(
    ps: &ProfileStore,
    tenant: &str,
    live: &[WrittenObjMeta],
    prior: Option<&[u8]>,
    sample_bytes: u64,
    max_rows: usize,
    now_ms: i64,
) -> Result<Option<Current>, String> {
    publish_trained(ps, tenant, live, prior, sample_bytes, max_rows, now_ms).map(|p| p.map(|(c, _)| c))
}

/// [`train_and_publish`], keeping the published profile's bytes too.
fn publish_trained(
    ps: &ProfileStore,
    tenant: &str,
    live: &[WrittenObjMeta],
    prior: Option<&[u8]>,
    sample_bytes: u64,
    max_rows: usize,
    now_ms: i64,
) -> Result<Option<(Current, Vec<u8>)>, String> {
    let keys = sample_objects(live, sample_bytes);
    if keys.is_empty() {
        return Ok(None);
    }
    let Some(t) = train_tenant(ps.store, &keys, prior, max_rows)? else {
        return Ok(None);
    };
    let sample_bytes = live.iter().filter(|o| keys.contains(&o.key)).map(|o| o.size).sum();
    publish(ps, tenant, t, keys.len(), sample_bytes, now_ms)
}

/// Stores `t` and points `current` at it, unless it is the prior unchanged.
fn publish(ps: &ProfileStore, tenant: &str, t: TrainedProfile, objects: usize, sample_bytes: u64, now_ms: i64) -> Result<Option<(Current, Vec<u8>)>, String> {
    if t.unchanged {
        return Ok(None);
    }
    let cur = Current {
        hash: ps.put_profile(tenant, &t.bytes)?,
        at_ms: now_ms,
        edition: profile_edition(&t.bytes)?,
        objects: objects as u64,
        sample_bytes,
        rows: t.rows,
    };
    ps.point_current(tenant, &cur)?;
    Ok(Some((cur, t.bytes)))
}

/// The compactor's one call per tenant: trains when `train_due` says so. The caller resets
/// `stats.fit` and records the attempt time whenever the decision was not `None`, whatever the
/// result, so a failed or unchanged training attempt is retried only every `min_interval`.
pub fn auto_train(
    ps: &ProfileStore,
    tenant: &str,
    live: &[WrittenObjMeta],
    prior: Option<&[u8]>,
    stats: &TenantCodecStats,
    policy: &TrainPolicy,
    now_ms: i64,
) -> Result<(Decision, Option<Current>), String> {
    let d = train_due(stats, policy);
    if d == Decision::None {
        return Ok((d, None));
    }
    let cur = train_and_publish(ps, tenant, live, prior, policy.sample_bytes, TRAIN_MAX_ROWS, now_ms)?;
    Ok((d, cur))
}

/// The per-tenant state a compactor keeps between passes, in memory: a cold start begins with no
/// fit and no attempt, while the profile's age comes from the stored pointer.
#[derive(Default)]
pub struct AutoTrainer {
    tenants: std::sync::Mutex<std::collections::HashMap<String, TrainerState>>,
}

#[derive(Default)]
struct TrainerState {
    /// The profile `fit` was measured under.
    hash: String,
    fit: PlanFit,
    last_attempt_ms: Option<i64>,
    /// The current pointer's `at_ms` as last read (inner None: no profile); None until read.
    current: Option<Option<i64>>,
}

impl AutoTrainer {
    /// Adds a compaction's fit under profile `hash`; a different hash than before restarts the sum.
    pub fn record_fit(&self, tenant: &str, hash: &str, fit: &PlanFit) {
        let mut g = self.tenants.lock().unwrap();
        let st = g.entry(tenant.to_string()).or_default();
        if st.hash != hash {
            st.hash = hash.to_string();
            st.fit = PlanFit::default();
            st.current = None;
        }
        st.fit.add(fit);
    }

    /// One `auto_train` check for `tenant` over its live objects at `now_ms`, logging any decision.
    /// Returns the new current pointer and its profile when one was published. Touches the bucket only when the
    /// in-memory state (last attempt, cached pointer age, fit, live bytes) allows a training.
    pub fn check(
        &self,
        ps: &ProfileStore,
        tenant: &str,
        live: impl FnOnce() -> Result<Vec<crate::storage::ObjMeta>, String>,
        policy: &TrainPolicy,
        now_ms: i64,
    ) -> Option<(Current, Vec<u8>)> {
        let (cached, drifted) = {
            let mut g = self.tenants.lock().unwrap();
            let st = g.entry(tenant.to_string()).or_default();
            if st.last_attempt_ms.is_some_and(|a| age_of(a, now_ms) < policy.min_interval) { return None; }
            (st.current, fit_drifted(&st.fit, policy))
        };
        if let Some(Some(at)) = cached {
            if !drifted || age_of(at, now_ms) < policy.min_interval { return None; }
        }
        let live = match live() {
            Ok(l) => l,
            Err(e) => {
                eprintln!("train: tenant={tenant} list objects: {e}");
                return None;
            }
        };
        let live_bytes: u64 = live.iter().map(|o| o.raw_or_size()).sum();
        // Past the cached-pointer gate, a known profile implies `drifted`.
        if !drifted && live_bytes < policy.min_live_bytes { return None; }
        let loaded = match ps.load_current(tenant) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("train: tenant={tenant} load current: {e}");
                return None;
            }
        };
        let cur = loaded.as_ref().map(|c| &c.0);
        let stats = {
            let mut g = self.tenants.lock().unwrap();
            let st = g.entry(tenant.to_string()).or_default();
            let hash = cur.map_or("", |c| c.hash.as_str());
            if st.hash != hash {
                st.hash = hash.to_string();
                st.fit = PlanFit::default();
            }
            st.current = Some(cur.map(|c| c.at_ms));
            TenantCodecStats {
                live_bytes,
                profile_age: cur.map(|c| age_of(c.at_ms, now_ms)),
                since_attempt: st.last_attempt_ms.map(|a| age_of(a, now_ms)),
                fit: st.fit,
            }
        };
        let what = match train_due(&stats, policy) {
            Decision::None => return None,
            Decision::Initial => "initial".to_string(),
            Decision::Retrain { reason } => format!("retrain ({reason})"),
        };
        let objs: Vec<_> = live.iter().map(training_object).collect();
        let start = std::time::Instant::now();
        let prior = loaded.as_ref().map(|c| c.1.as_slice());
        let res = publish_trained(ps, tenant, &objs, prior, policy.sample_bytes, TRAIN_MAX_ROWS, now_ms);
        let secs = start.elapsed().as_secs_f64();
        let out = match res {
            Ok(Some(p)) => {
                let c = &p.0;
                eprintln!(
                    "train: tenant={tenant} {what} rows={} objects={} {secs:.1}s hash={}",
                    c.rows, c.objects, c.hash
                );
                Some(p)
            }
            Ok(None) => {
                eprintln!("train: tenant={tenant} {what} {secs:.1}s no new profile");
                None
            }
            Err(e) => {
                eprintln!("train: tenant={tenant} {what} {secs:.1}s failed: {e}");
                None
            }
        };
        let mut g = self.tenants.lock().unwrap();
        let st = g.entry(tenant.to_string()).or_default();
        st.fit = PlanFit::default();
        st.last_attempt_ms = Some(now_ms);
        if let Some((c, _)) = &out {
            st.hash = c.hash.clone();
            st.current = Some(Some(c.at_ms));
        }
        out
    }
}

impl AutoTrainer {
    /// Before a lasting merge: whether `current` still places the merge's `inputs`. A lasting
    /// object keeps its profile, and drift that no earlier merge reported would otherwise be
    /// written into it. Samples the inputs as training does, encodes `FIT_ROWS` of them under
    /// `current`, and when too many fall outside, retrains on the sample and publishes. Returns
    /// the new current pointer and profile when one was published.
    pub fn check_inputs(
        &self,
        ps: &ProfileStore,
        tenant: &str,
        inputs: &[crate::storage::ObjMeta],
        current: &(Current, Vec<u8>),
        policy: &TrainPolicy,
        now_ms: i64,
    ) -> Option<(Current, Vec<u8>)> {
        {
            let g = self.tenants.lock().unwrap();
            if g.get(tenant).and_then(|st| st.last_attempt_ms).is_some_and(|a| age_of(a, now_ms) < policy.min_interval) { return None; }
        }
        if age_of(current.0.at_ms, now_ms) < policy.min_interval { return None; }
        let objs: Vec<_> = inputs.iter().map(training_object).collect();
        let keys = sample_objects(&objs, policy.sample_bytes);
        let opts = zform::TrainOptions { max_sample_rows: TRAIN_MAX_ROWS, framing: zform::FramingSpec::LengthU32Le, ..Default::default() };
        let start = std::time::Instant::now();
        // Ok(None): the profile fits and nothing counts as an attempt.
        let result = (|| -> Result<Option<Option<(Current, Vec<u8>)>>, String> {
            let (sample, count) = collect_sample(ps.store, &keys, opts.max_sample_rows, opts.max_sample_bytes)?;
            let fit = super::lines::profile_fit(&current.1, &every_nth_frame(&sample, count.div_ceil(FIT_ROWS)))?;
            if !fit_drifted(&fit, policy) { return Ok(None); }
            eprintln!("train: tenant={tenant} retrain (merge inputs residual {:.1}% of {} sampled _msg rows)", fit.residual_rate() * 100.0, fit.rows);
            let Some(t) = train_collected(&sample, count, Some(&current.1), &opts)? else { return Ok(Some(None)) };
            let sample_bytes = objs.iter().filter(|o| keys.contains(&o.key)).map(|o| o.size).sum();
            publish(ps, tenant, t, keys.len(), sample_bytes, now_ms).map(Some)
        })();
        let out = match result {
            Ok(None) => return None,
            Ok(Some(None)) => {
                eprintln!("train: tenant={tenant} {:.1}s no new profile", start.elapsed().as_secs_f64());
                None
            }
            Ok(Some(Some(p))) => {
                eprintln!("train: tenant={tenant} rows={} objects={} {:.1}s hash={}", p.0.rows, p.0.objects, start.elapsed().as_secs_f64(), p.0.hash);
                Some(p)
            }
            Err(e) => {
                eprintln!("train: tenant={tenant} merge inputs check failed: {e}");
                None
            }
        };
        let mut g = self.tenants.lock().unwrap();
        let st = g.entry(tenant.to_string()).or_default();
        st.fit = PlanFit::default();
        st.last_attempt_ms = Some(now_ms);
        if let Some((c, _)) = &out {
            st.hash = c.hash.clone();
            st.current = Some(Some(c.at_ms));
        }
        out
    }
}

/// Rows a pre-merge fit check encodes.
const FIT_ROWS: usize = 4096;

/// Every `n`-th message of a length-framed sample.
fn every_nth_frame(sample: &[u8], n: usize) -> Vec<u8> {
    let (mut out, mut rest, mut i) = (Vec::new(), sample, 0usize);
    while rest.len() >= 4 {
        let len = 4 + u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let (frame, next) = rest.split_at(len.min(rest.len()));
        if i % n.max(1) == 0 { out.extend_from_slice(frame); }
        rest = next;
        i += 1;
    }
    out
}

/// Age of a pointer set at `at_ms`, for `TenantCodecStats::profile_age`.
pub fn age_of(at_ms: i64, now_ms: i64) -> Duration {
    Duration::from_millis(now_ms.saturating_sub(at_ms).max(0) as u64)
}

pub fn now_ms() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as i64).unwrap_or(0)
}

fn training_object(o: &crate::storage::ObjMeta) -> WrittenObjMeta {
    WrittenObjMeta {
        key: o.key.clone(), level: o.level.clone(), owner: String::new(),
        min_t: o.min_t, max_t: o.max_t, id: 0, size: o.size, idx_len: o.idx_len as usize,
        summary_bloom: Vec::new(), routing_summary: Vec::new(), profile_hash: String::new(),
    }
}

/// Every object the tenant's manifests list.
pub fn live_objects(store: &dyn ObjectStore, root: &str, tenant: &str) -> Result<Vec<WrittenObjMeta>, String> {
    let dir = format!("{}/_manifest/", tenant_prefix(root, tenant));
    let mut out = Vec::new();
    for o in store.list(&dir).map_err(|e| e.to_string())? {
        if o.key.ends_with(".json") {
            let bytes = store.get(&o.key).map_err(|e| e.to_string())?;
            let doc = parse_json_val(&bytes, &mut 0)?;
            if doc.as_obj().is_some_and(|d| d.contains_key("objects")) {
                let manifest = crate::storage::decode_manifest_doc(&bytes).map_err(|e| e.to_string())?;
                out.extend(manifest.objects.iter().map(training_object));
            } else {
                out.extend(parse_manifest(&bytes)?.0);
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    out.retain(|o| seen.insert(o.key.clone()));
    Ok(out)
}

// ---- CLI --------------------------------------------------------------------

pub fn try_run_cli(args: &[String]) -> Option<Result<(), String>> {
    (args.get(1).map(String::as_str) == Some("profile")).then(|| run_profile(&args[2..]))
}

fn open_store(loc: &str) -> Result<std::sync::Arc<dyn ObjectStore>, String> {
    use crate::storage::{FsBucket, S3Bucket, S3Config};
    let Some(bucket) = loc.strip_prefix("s3://") else {
        return Ok(FsBucket::open(loc).map_err(|e| e.to_string())?);
    };
    let env = |ks: &[&str], def: &str| {
        ks.iter().find_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty())).unwrap_or_else(|| def.to_string())
    };
    Ok(S3Bucket::new(S3Config {
        endpoint: env(&["TSDB_S3_ENDPOINT", "AWS_ENDPOINT_URL_S3", "AWS_ENDPOINT_URL"], "http://localhost:9000"),
        region: env(&["TSDB_S3_REGION", "AWS_REGION"], "us-east-1"),
        bucket: bucket.trim_end_matches('/').to_string(),
        access_key: env(&["TSDB_S3_ACCESS_KEY", "AWS_ACCESS_KEY_ID"], "minioadmin"),
        secret_key: env(&["TSDB_S3_SECRET_KEY", "AWS_SECRET_ACCESS_KEY"], "minioadmin"),
    })
    .map_err(|e| e.to_string())?)
}

fn run_profile(args: &[String]) -> Result<(), String> {
    let usage = "usage: pikatel profile <dir|s3://bucket> <tenant> {show|train|set <hash>} [--root=logs] [--sample-bytes=N] [--max-rows=N]";
    let (mut root, mut sample_bytes, mut max_rows) = ("logs".to_string(), TrainPolicy::default().sample_bytes, TRAIN_MAX_ROWS);
    let mut pos = Vec::new();
    for a in args {
        if let Some(v) = a.strip_prefix("--root=") {
            root = v.to_string();
        } else if let Some(v) = a.strip_prefix("--sample-bytes=") {
            sample_bytes = v.parse().map_err(|_| usage.to_string())?;
        } else if let Some(v) = a.strip_prefix("--max-rows=") {
            max_rows = v.parse().map_err(|_| usage.to_string())?;
        } else if a.starts_with("--") {
            return Err(format!("unknown flag {a}\n{usage}"));
        } else {
            pos.push(a.as_str());
        }
    }
    let (loc, tenant, cmd) = match pos[..] {
        [l, t, c, ..] => (l, t, c),
        _ => return Err(usage.into()),
    };
    let store = open_store(loc)?;
    let ps = ProfileStore::new(&*store, &root);
    match (cmd, &pos[3..]) {
        ("show", []) => {
            let cur = ps.load_current(tenant)?.map(|c| c.0);
            match &cur {
                Some(c) => println!("current {}", c.to_json()),
                None => println!("current none"),
            }
            for h in ps.list_profiles(tenant)? {
                let mark = if cur.as_ref().is_some_and(|c| c.hash == h) { " *" } else { "" };
                println!("{h}{mark}");
            }
            Ok(())
        }
        ("train", []) => {
            let live = live_objects(&*store, &root, tenant)?;
            let prior = ps.load_current(tenant)?.map(|c| c.1);
            match train_and_publish(&ps, tenant, &live, prior.as_deref(), sample_bytes, max_rows, now_ms())? {
                Some(c) => println!("current {}", c.to_json()),
                None => println!("no new profile ({} live objects)", live.len()),
            }
            Ok(())
        }
        ("set", [hash]) => {
            let bytes = ps.load_profile(tenant, hash)?.ok_or_else(|| format!("no profile {hash}"))?;
            let cur = Current { hash: hash.to_string(), at_ms: now_ms(), edition: profile_edition(&bytes)?, ..Current::default() };
            ps.set_current(tenant, &cur)?;
            println!("current {}", cur.to_json());
            Ok(())
        }
        _ => Err(usage.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text::rows::{compact, ingest_rows, CompactOpts, IngestOpts, Row, Target};
    use crate::storage::MemBucket;

    fn json_rows(n: usize, extra: &str) -> Vec<Row> {
        (0..n)
            .map(|i| Row {
                ts_ns: 1_700_000_000_000_000_000 + i as i64 * 1_000_000,
                labels: vec![("app".into(), "gh".into())],
                msg: format!(
                    r#"{{"id":"{i}","type":"{}","actor":{{"id":{},"login":"a{}","url":"https://api/users/a{}"}},"tags":["t{}","u{}"],"ok":{}{extra}}}"#,
                    ["Push", "Watch", "Fork"][i % 3],
                    i * 31,
                    i % 17,
                    i % 17,
                    i % 4,
                    i % 6,
                    i % 2 == 0
                ),
                fields: Vec::new(),
            })
            .collect()
    }

    /// Ingests rows as several raw objects; returns their metas.
    fn ingest(store: &dyn ObjectStore, rows: Vec<Row>) -> Vec<WrittenObjMeta> {
        let opts = IngestOpts { flush_bytes: 16 << 10, ..IngestOpts::default() };
        let mut out = Vec::new();
        for chunk in rows.chunks(100) {
            out.extend(ingest_rows("t1", chunk.to_vec(), &Target::Bucket(store), opts.clone()).unwrap());
        }
        out
    }

    fn obj_metas(objs: Vec<WrittenObjMeta>) -> Vec<crate::storage::ObjMeta> {
        objs.into_iter()
            .map(|o| crate::storage::ObjMeta {
                count_tail: 0,
                key: o.key,
                level: o.level,
                min_t: o.min_t,
                max_t: o.max_t,
                size: o.size,
                idx_len: o.idx_len as u64,
                bloom: Vec::new(),
                routing: Vec::new(),
                raw_size: 0,
            })
            .collect()
    }

    #[test]
    fn check_touches_the_bucket_only_when_training_can_be_due() {
        use crate::storage::{ObjectInfo, StoreError};
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        struct Counted { inner: std::sync::Arc<MemBucket>, ops: AtomicUsize }
        impl Counted { fn op(&self) -> &MemBucket { self.ops.fetch_add(1, Relaxed); &self.inner } }
        impl ObjectStore for Counted {
            fn get(&self, key: &str) -> Result<Vec<u8>, StoreError> { self.op().get(key) }
            fn get_range(&self, key: &str, off: u64, len: u64) -> Result<Vec<u8>, StoreError> { self.op().get_range(key, off, len) }
            fn put(&self, key: &str, data: &[u8]) -> Result<(), StoreError> { self.op().put(key, data) }
            fn list(&self, prefix: &str) -> Result<Vec<ObjectInfo>, StoreError> { self.op().list(prefix) }
            fn delete(&self, key: &str) -> Result<(), StoreError> { self.op().delete(key) }
            fn stat(&self, key: &str) -> Result<ObjectInfo, StoreError> { self.op().stat(key) }
        }
        let b = Counted { inner: MemBucket::new(), ops: AtomicUsize::new(0) };
        let live = obj_metas(ingest(&b, json_rows(300, "")));
        let ps = ProfileStore::new(&b, "logs");
        let ops = || b.ops.swap(0, Relaxed);
        let (at, hour) = (AutoTrainer::default(), 3_600_000);
        ops();
        let small = TrainPolicy { min_live_bytes: u64::MAX, ..TrainPolicy::default() };
        assert!(at.check(&ps, "t1", || Ok(live.clone()), &small, 1000).is_none());
        assert_eq!(ops(), 0, "below the size threshold");
        let policy = TrainPolicy { min_live_bytes: 0, ..TrainPolicy::default() };
        let first = at.check(&ps, "t1", || Ok(live.clone()), &policy, 1000).expect("initial profile").0;
        // The pointer read, a GET per sampled object, then the profile and pointer PUTs.
        assert_eq!(ops(), 1 + live.len() + 2);
        // The published pointer is cached: past the interval with a good fit, nothing is read or listed.
        let listed = std::cell::Cell::new(false);
        assert!(at.check(&ps, "t1", || { listed.set(true); Ok(live.clone()) }, &policy, 1000 + 2 * hour).is_none());
        assert_eq!((ops(), listed.get()), (0, false));
        at.record_fit("t1", &first.hash, &PlanFit { rows: 1000, residual_rows: 600, bytes: 1000, residual_bytes: 600 });
        assert!(at.check(&ps, "t1", || Ok(live.clone()), &policy, 1000 + 2 * hour).is_none(), "same data retrains unchanged");
        assert!(ops() > 0);
        assert!(at.check(&ps, "t1", || Ok(live.clone()), &policy, 1000 + 2 * hour + 1).is_none());
        assert_eq!(ops(), 0, "inside min_interval of the attempt");
    }

    #[test]
    fn byte_budget_keeps_later_objects_in_training() {
        let b = MemBucket::new();
        let mut objects = ingest(&*b, json_rows(64, ""));
        let mut later = json_rows(64, "");
        for row in &mut later {
            row.ts_ns += 1_000_000_000;
            row.msg = row.msg.replace("\"id\":", "\"later\":");
        }
        objects.extend(ingest(&*b, later));
        let keys: Vec<_> = objects.iter().map(|o| o.key.clone()).collect();
        assert_eq!(keys.len(), 2);
        let opts = zform::TrainOptions {
            max_sample_rows: 128, max_sample_bytes: 2048,
            framing: zform::FramingSpec::LengthU32Le, ..Default::default()
        };
        let trained = train_sample(&*b, &keys, None, &opts).unwrap().unwrap();
        let profile = zform::Profile::from_bytes(&trained.bytes, &zform::DecodeBudget::default()).unwrap();
        for name in ["$.id", "$.later"] {
            assert!(profile.plan.columns.iter().any(|c| c.name == name), "missing {name}");
        }
        assert!(trained.rows < 128);
    }

    #[test]
    fn zform_profiles_sample_publish_and_retrain_without_changing_codec() {
        let b = MemBucket::new();
        let ps = ProfileStore::new(&*b, "logs");
        let live = ingest(&*b, json_rows(300, ""));
        let keys: Vec<_> = live.iter().map(|o| o.key.clone()).collect();
        let bounded = train_tenant(&*b, &keys, None, 47).unwrap().unwrap();
        assert!(bounded.rows > 0 && bounded.rows <= 47);
        assert_eq!(profile_edition(&bounded.bytes).unwrap(), 1);
        assert!(train_tenant(&*b, &keys, None, 0).is_err());
        assert!(train_tenant(&*b, &[], None, 47).unwrap().is_none());

        let current = train_and_publish(&ps, "t1", &live, None, 64 << 20, 300, 1000).unwrap().unwrap();
        let (_, bytes) = ps.load_current("t1").unwrap().unwrap();
        assert_eq!(profile_edition(&bytes).unwrap(), 1);
        assert_eq!(current.edition, 1);
        let again = train_tenant(&*b, &keys, Some(&bytes), 300).unwrap().unwrap();
        assert!(again.unchanged);
        assert_eq!(again.bytes, bytes);

        let drift = ingest(&*b, json_rows(300, r#", "new_field":{"nested":true}"#));
        let stats = TenantCodecStats {
            profile_age: Some(Duration::from_secs(7200)),
            fit: PlanFit { rows: 300, residual_rows: 300, bytes: 300, residual_bytes: 300 },
            ..Default::default()
        };
        let (decision, trained) = auto_train(&ps, "t1", &drift, Some(&bytes), &stats, &TrainPolicy::default(), 7_201_000).unwrap();
        assert!(matches!(decision, Decision::Retrain { .. }));
        assert_ne!(trained.unwrap().hash, current.hash);
        assert_eq!(profile_edition(&ps.load_current("t1").unwrap().unwrap().1).unwrap(), 1);

        // A matching hash alone does not make malformed codec bytes publishable.
        let invalid = b"ZFP1bad";
        let hash = sha256_hex(invalid);
        b.put(&ps.profile_key("t1", &hash), invalid).unwrap();
        assert!(ps.load_profile("t1", &hash).unwrap().is_none());
        assert!(ps.set_current("t1", &Current { hash, ..Default::default() }).is_err());
    }

    #[test]
    fn put_current_round_trip() {
        let b = MemBucket::new();
        let ps = ProfileStore::new(&*b, "logs");
        let live = ingest(&*b, json_rows(300, ""));
        let keys: Vec<String> = live.iter().map(|o| o.key.clone()).collect();
        let profile = train_tenant(&*b, &keys, None, TRAIN_MAX_ROWS).unwrap().unwrap().bytes;

        assert!(ps.load_current("t1").unwrap().is_none());
        assert!(ps.put_profile("t1", b"not a profile").is_err());
        let h = ps.put_profile("t1", &profile).unwrap();
        assert_eq!(h, sha256_hex(&profile));
        assert_eq!(ps.put_profile("t1", &profile).unwrap(), h);
        assert_eq!(ps.profile_key("t1", &h), format!("logs/t1/_codec/v1/{h}"));
        assert_eq!(ps.list_profiles("t1").unwrap(), vec![h.clone()]);
        assert!(ps.set_current("t1", &Current { hash: "0".repeat(64), ..Current::default() }).is_err());

        let cur = Current { hash: h.clone(), at_ms: 1234, edition: 1, objects: 3, sample_bytes: 99, rows: 300 };
        ps.set_current("t1", &cur).unwrap();
        let (got, bytes) = ps.load_current("t1").unwrap().unwrap();
        assert_eq!((got, bytes), (cur, profile.clone()));
        // Optional training statistics can be absent; a corrupted object is a miss.
        b.put(&ps.current_key("t1"), format!(r#"{{"hash":"{h}","at":5}}"#).as_bytes()).unwrap();
        assert_eq!(ps.load_current("t1").unwrap().unwrap().0.at_ms, 5);
        b.put(&ps.profile_key("t1", &h), b"ZFP1bad").unwrap();
        assert!(ps.load_current("t1").unwrap().is_none());
    }

    #[test]
    fn policy_decisions() {
        let p = TrainPolicy::default();
        let hour = Duration::from_secs(3600);
        let below = TenantCodecStats { live_bytes: (256 << 20) - 1, ..Default::default() };
        assert_eq!(train_due(&below, &p), Decision::None);
        let initial = TenantCodecStats { live_bytes: 256 << 20, ..Default::default() };
        assert_eq!(train_due(&initial, &p), Decision::Initial);
        // A failed attempt holds off the next one.
        let tried = TenantCodecStats { since_attempt: Some(hour / 2), ..initial.clone() };
        assert_eq!(train_due(&tried, &p), Decision::None);

        let fit = |rows, resid| PlanFit { rows, residual_rows: resid, bytes: rows * 100, residual_bytes: resid * 100 };
        let drifted = TenantCodecStats { live_bytes: 1 << 30, profile_age: Some(2 * hour), fit: fit(1000, 60), ..Default::default() };
        assert!(matches!(train_due(&drifted, &p), Decision::Retrain { .. }));
        let fine = TenantCodecStats { fit: fit(1000, 50), ..drifted.clone() };
        assert_eq!(train_due(&fine, &p), Decision::None);
        // Byte share alone triggers.
        let heavy = TenantCodecStats { fit: PlanFit { rows: 1000, residual_rows: 10, bytes: 1000, residual_bytes: 200 }, ..drifted.clone() };
        assert!(matches!(train_due(&heavy, &p), Decision::Retrain { .. }));
        let few = TenantCodecStats { fit: fit(20, 20), ..drifted.clone() };
        assert_eq!(train_due(&few, &p), Decision::None);
        let young = TenantCodecStats { profile_age: Some(hour / 4), ..drifted.clone() };
        assert_eq!(train_due(&young, &p), Decision::None);
        let recent_attempt = TenantCodecStats { since_attempt: Some(hour / 4), ..drifted };
        assert_eq!(train_due(&recent_attempt, &p), Decision::None);
    }

    #[test]
    fn plain_prose_trains_and_waits() {
        let b = MemBucket::new();
        let ps = ProfileStore::new(&*b, "logs");
        let (verbs, nouns) = (["parse", "index", "override", "compress"], ["firewall", "matrix", "card", "feed"]);
        let rows: Vec<Row> = (0..300)
            .map(|i| Row {
                ts_ns: 1_700_000_000_000_000_000 + i as i64 * 1_000_000,
                labels: vec![("app".into(), "x".into())],
                msg: format!("Try to {} the {}, maybe it will {} the online {}!", verbs[i % 4], nouns[i / 4 % 4], verbs[i / 16 % 4], nouns[i / 64 % 4]),
                fields: Vec::new(),
            })
            .collect();
        let live = obj_metas(ingest(&*b, rows));
        let policy = TrainPolicy { min_live_bytes: 0, ..TrainPolicy::default() };
        let at = AutoTrainer::default();
        assert!(at.check(&ps, "t1", || Ok(live.clone()), &policy, 1000).is_some());
        assert!(ps.load_current("t1").unwrap().is_some());
        // The attempt is remembered: the next pass inside min_interval does not train again.
        assert_eq!(at.tenants.lock().unwrap()["t1"].last_attempt_ms, Some(1000));
        assert!(at.check(&ps, "t1", || Ok(live.clone()), &policy, 2000).is_none());
        assert_eq!(at.tenants.lock().unwrap()["t1"].last_attempt_ms, Some(1000));
    }

    #[test]
    fn sampling_strides_over_time() {
        let objs: Vec<WrittenObjMeta> = (0..10)
            .map(|i| WrittenObjMeta {
                key: format!("o{i}"),
                level: "raw".into(),
                owner: "w0".into(),
                min_t: i,
                max_t: i,
                id: i as u64,
                size: 10,
                idx_len: 0,
                summary_bloom: Vec::new(),
                routing_summary: Vec::new(),
                profile_hash: String::new(),
            })
            .collect();
        assert_eq!(sample_objects(&objs, 30), vec!["o9", "o5", "o1"]);
        assert_eq!(sample_objects(&objs, 1000).len(), 10);
        assert!(sample_objects(&objs, 5).is_empty());
    }

    #[test]
    fn lasting_merge_inputs_retrain_a_profile_they_drifted_from() {
        let b = MemBucket::new();
        let ps = ProfileStore::new(&*b, "logs");
        let live = ingest(&*b, json_rows(300, ""));
        train_and_publish(&ps, "t1", &live, None, 64 << 20, TRAIN_MAX_ROWS, 0).unwrap().unwrap();
        let current = ps.load_current("t1").unwrap().unwrap();
        let (trainer, policy, hour) = (AutoTrainer::default(), TrainPolicy::default(), 3_600_000);

        // Inputs the profile places, or a profile set too recently: nothing trains.
        assert!(trainer.check_inputs(&ps, "t1", &obj_metas(live.clone()), &current, &policy, hour).is_none());
        let mut drifted = json_rows(300, r#","code_of_conduct":{"key":"x"}"#);
        drifted.iter_mut().for_each(|r| r.ts_ns += 1 << 40);
        let mut inputs = obj_metas(ingest(&*b, drifted));
        inputs.extend(obj_metas(live));
        assert!(trainer.check_inputs(&ps, "t1", &inputs, &current, &policy, hour - 1).is_none());

        let (new, _) = trainer.check_inputs(&ps, "t1", &inputs, &current, &policy, hour).expect("retrained");
        assert_ne!(new.hash, current.0.hash);
        assert_eq!(ps.load_current("t1").unwrap().unwrap().0, new);
        // The attempt starts the interval again, before anything is read.
        assert!(trainer.check_inputs(&ps, "t1", &inputs, &(Current { at_ms: 0, ..new }, Vec::new()), &policy, 2 * hour - 1).is_none());
    }

    #[test]
    fn train_retrain_and_compaction_residuals() {
        let b = MemBucket::new();
        let ps = ProfileStore::new(&*b, "logs");
        let live = ingest(&*b, json_rows(300, ""));
        assert!(live.len() > 1);

        let cur = train_and_publish(&ps, "t1", &live, None, 64 << 20, TRAIN_MAX_ROWS, 1000).unwrap().unwrap();
        assert_eq!((cur.edition, cur.objects, cur.rows), (1, live.len() as u64, 300));
        let (_, profile) = ps.load_current("t1").unwrap().unwrap();
        // The file reader the compaction CLI uses takes it as is.
        let dir = std::env::temp_dir().join(format!("profile-store-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(&cur.hash);
        std::fs::write(&path, &profile).unwrap();
        let (raw, hash) = super::super::compaction::load_codec_profile(&path).unwrap();
        assert_eq!((raw.clone(), hash.as_str()), (profile.clone(), cur.hash.as_str()));
        assert_eq!(profile_edition(&raw).unwrap(), 1);

        // Retraining on the same data on top of it is stable: nothing new to publish.
        let keys: Vec<String> = live.iter().map(|o| o.key.clone()).collect();
        let again = train_tenant(&*b, &keys, Some(&profile), TRAIN_MAX_ROWS).unwrap().unwrap();
        assert!(again.unchanged);
        assert_eq!(again.bytes, profile);
        assert!(train_and_publish(&ps, "t1", &live, ps.load_current("t1").unwrap().map(|c| c.1).as_deref(), 64 << 20, TRAIN_MAX_ROWS, 2000).unwrap().is_none());

        // Compaction under the profile counts residual rows: none for the trained shape, all for
        // rows with a member the plan lacks.
        let opts = CompactOpts { spool_dir: dir.clone(), ..CompactOpts::default() };
        let rep = compact("t1", &Target::Bucket(&*b), &keys, Some(&profile), &Target::Bucket(&*b), &opts).unwrap();
        assert_eq!((rep.fit.rows, rep.fit.residual_rows), (300, 0));
        let mut drifted = json_rows(300, r#","code_of_conduct":{"key":"x"}"#);
        drifted.iter_mut().for_each(|r| r.ts_ns += 1 << 40); // distinct object keys
        let drift = ingest(&*b, drifted);
        let dkeys: Vec<String> = drift.iter().map(|o| o.key.clone()).collect();
        let rep = compact("t1", &Target::Bucket(&*b), &dkeys, Some(&profile), &Target::Bucket(&*b), &opts).unwrap();
        assert_eq!((rep.fit.rows, rep.fit.residual_rows), (300, 300));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
