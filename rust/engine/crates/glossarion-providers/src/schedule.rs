//! Time-based API key scheduling: "Disable schedule" and "Request Queue" (the Rust port of the core of
//! `src/request_schedule.py`).
//!
//! A schedule is a list of daily time windows, the weekdays they apply to and the timezone they are
//! written in. Stored as JSON:
//! `{"windows": [{"start": "01:00", "end": "04:00"}], "weekdays": [0,1,2,3,4], "timezone": "UTC",
//!   "enabled": true}`; `{}` or a missing value means no schedule, `"enabled": false` keeps the windows
//! but switches the schedule off.
//!
//! * Disable schedule (per pool key, `disable_schedule`): during a window the key counts as disabled.
//! * Request Queue (per pool key `queue_schedule`; the main key via `request_queue_schedule`):
//!   requests that would use the key wait until its window ends. A pool prefers keys outside any
//!   window and only waits when every usable key is queued (until the earliest window end).

use chrono::{DateTime, Datelike, Duration, LocalResult, NaiveDate, NaiveDateTime, TimeZone, Utc};
use chrono_tz::Tz;
use serde_json::{json, Value};

pub const DISABLE_FIELD: &str = "disable_schedule";
pub const QUEUE_FIELD: &str = "queue_schedule";
pub const MAIN_QUEUE_CONFIG_KEY: &str = "request_queue_schedule";
pub const LOG_INTERVAL_SECONDS: u64 = 180;
const MINUTES_PER_DAY: u32 = 24 * 60;
const MAX_CHAIN: usize = 16;
pub const WEEKDAY_NAMES: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/// Minutes after midnight; `end <= start` wraps past midnight (`end == start` is a whole 24 h window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub start: u32,
    pub end: u32,
}

impl Window {
    pub fn wraps(&self) -> bool {
        self.end <= self.start
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub windows: Vec<Window>,
    /// 0 = Monday ... 6 = Sunday: the day a window STARTS on
    pub weekdays: Vec<u8>,
    /// "UTC", "local" or an IANA name
    pub timezone: String,
}

#[derive(Debug, Clone, Copy)]
enum Zone {
    Utc,
    Local,
    Named(Tz),
}

fn resolve_zone(name: &str) -> Zone {
    let key = name.trim();
    let lower = key.to_ascii_lowercase();
    if lower.is_empty() || lower == "local" || lower == "system" {
        return Zone::Local;
    }
    if matches!(lower.as_str(), "utc" | "z" | "gmt" | "etc/utc") {
        return Zone::Utc;
    }
    match key.parse::<Tz>() {
        Ok(tz) => Zone::Named(tz),
        Err(_) => Zone::Local,
    }
}

pub fn zone_is_known(name: &str) -> bool {
    let key = name.trim();
    let lower = key.to_ascii_lowercase();
    lower.is_empty()
        || matches!(lower.as_str(), "local" | "system" | "utc" | "z" | "gmt" | "etc/utc")
        || key.parse::<Tz>().is_ok()
}

fn to_utc_from_local<T: TimeZone>(tz: &T, naive: NaiveDateTime) -> DateTime<Utc> {
    match tz.from_local_datetime(&naive) {
        LocalResult::Single(d) => d.with_timezone(&Utc),
        LocalResult::Ambiguous(a, _) => a.with_timezone(&Utc),
        LocalResult::None => tz
            .from_local_datetime(&(naive + Duration::hours(1)))
            .earliest()
            .map(|d| d.with_timezone(&Utc))
            .unwrap_or_else(|| Utc.from_utc_datetime(&naive)),
    }
}

impl Zone {
    fn local_date(&self, moment: DateTime<Utc>) -> NaiveDate {
        match self {
            Zone::Utc => moment.date_naive(),
            Zone::Local => moment.with_timezone(&chrono::Local).date_naive(),
            Zone::Named(tz) => moment.with_timezone(tz).date_naive(),
        }
    }

    /// Wall-clock `minutes` on `day` in this zone, as UTC.
    fn at(&self, day: NaiveDate, minutes: u32) -> DateTime<Utc> {
        let minutes = minutes % MINUTES_PER_DAY;
        let naive = day.and_hms_opt(0, 0, 0).expect("midnight exists") + Duration::minutes(minutes as i64);
        match self {
            Zone::Utc => Utc.from_utc_datetime(&naive),
            Zone::Local => to_utc_from_local(&chrono::Local, naive),
            Zone::Named(tz) => to_utc_from_local(tz, naive),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// (De)serialise
// ---------------------------------------------------------------------------------------------

/// `"7:05"` / `"07:05"` / `"24:00"` -> minutes after midnight (24:00 = 0).
pub fn parse_hhmm(value: &Value) -> Result<u32, String> {
    if let Some(n) = value.as_u64() {
        if n <= MINUTES_PER_DAY as u64 {
            return Ok((n as u32) % MINUTES_PER_DAY);
        }
        return Err(format!("invalid time {value}"));
    }
    let raw = value.as_str().unwrap_or("").trim().to_string();
    let parts: Vec<&str> = raw.split(':').collect();
    if parts.len() != 2 || !parts.iter().all(|p| !p.trim().is_empty() && p.trim().chars().all(|c| c.is_ascii_digit())) {
        return Err(format!("invalid time '{raw}' (use HH:MM)"));
    }
    let hours: u32 = parts[0].trim().parse().map_err(|_| format!("invalid time '{raw}'"))?;
    let mins: u32 = parts[1].trim().parse().map_err(|_| format!("invalid time '{raw}'"))?;
    if hours == 24 && mins == 0 {
        return Ok(0);
    }
    if hours >= 24 || mins >= 60 {
        return Err(format!("invalid time '{raw}' (use HH:MM, 00:00-23:59)"));
    }
    Ok(hours * 60 + mins)
}

pub fn format_hhmm(minutes: u32) -> String {
    let m = minutes % MINUTES_PER_DAY;
    format!("{:02}:{:02}", m / 60, m % 60)
}

fn parse_weekdays(value: Option<&Value>) -> Result<Vec<u8>, String> {
    let all: Vec<u8> = (0..7).collect();
    let Some(value) = value else { return Ok(all) };
    if value.is_null() {
        return Ok(all);
    }
    let items: Vec<Value> = match value {
        Value::String(s) => s
            .replace(';', ",")
            .split(',')
            .filter(|p| !p.trim().is_empty())
            .map(|p| Value::String(p.trim().to_string()))
            .collect(),
        Value::Array(a) => a.clone(),
        _ => return Err("'weekdays' must be a list".to_string()),
    };
    let mut out: Vec<u8> = Vec::new();
    for item in items {
        let day: i64 = if let Some(n) = item.as_i64() {
            n
        } else {
            let text = item.as_str().unwrap_or("").trim().to_string();
            if !text.is_empty() && text.chars().all(|c| c.is_ascii_digit()) {
                text.parse().unwrap_or(-1)
            } else {
                let head: String = text.chars().take(3).collect::<String>().to_lowercase();
                match WEEKDAY_NAMES.iter().position(|n| n.to_lowercase() == head) {
                    Some(i) => i as i64,
                    None => return Err(format!("invalid weekday {item}")),
                }
            }
        };
        if !(0..=6).contains(&day) {
            return Err(format!("invalid weekday {item} (0 = Monday ... 6 = Sunday)"));
        }
        if !out.contains(&(day as u8)) {
            out.push(day as u8);
        }
    }
    out.sort();
    Ok(out)
}

/// False when the config value is switched off (`"enabled": false`); a value without the flag counts
/// as on.
pub fn is_enabled_config(value: &Value) -> bool {
    let v = if let Some(s) = value.as_str() {
        serde_json::from_str::<Value>(s).unwrap_or(Value::Null)
    } else {
        value.clone()
    };
    !(v.get("enabled").and_then(|e| e.as_bool()) == Some(false))
}

fn parse(value: &Value, honor_enabled: bool) -> Result<Option<Schedule>, String> {
    let owned;
    let value = if let Some(s) = value.as_str() {
        if s.trim().is_empty() {
            return Ok(None);
        }
        owned = serde_json::from_str::<Value>(s).map_err(|e| format!("invalid schedule JSON: {e}"))?;
        &owned
    } else {
        value
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(obj) = value.as_object() else {
        if value.as_array().map(|a| a.is_empty()).unwrap_or(false) {
            return Ok(None);
        }
        return Err("a schedule is a JSON object".to_string());
    };
    if obj.is_empty() {
        return Ok(None);
    }
    if honor_enabled && !is_enabled_config(value) {
        return Ok(None);
    }
    let raw_windows = match obj.get("windows") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(a)) => a.clone(),
        Some(_) => return Err("'windows' must be a list".to_string()),
    };
    let mut windows: Vec<Window> = Vec::new();
    for raw in raw_windows {
        let (start, end) = if let Some(o) = raw.as_object() {
            (
                o.get("start").cloned().unwrap_or(Value::Null),
                o.get("end").cloned().unwrap_or(Value::Null),
            )
        } else if let Some(a) = raw.as_array().filter(|a| a.len() == 2) {
            (a[0].clone(), a[1].clone())
        } else {
            return Err(format!("invalid window {raw}"));
        };
        let w = Window {
            start: parse_hhmm(&start)?,
            end: parse_hhmm(&end)?,
        };
        if !windows.contains(&w) {
            windows.push(w);
        }
    }
    let tz_name = obj
        .get("timezone")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "local".to_string());
    if !zone_is_known(&tz_name) {
        return Err(format!("unknown timezone '{tz_name}'"));
    }
    let weekdays = parse_weekdays(obj.get("weekdays"))?;
    if windows.is_empty() || weekdays.is_empty() {
        return Ok(None);
    }
    Ok(Some(Schedule {
        windows,
        weekdays,
        timezone: tz_name,
    }))
}

/// The Schedule a config value holds, or None (empty, switched off, invalid, no windows).
pub fn from_config(value: &Value) -> Option<Schedule> {
    parse(value, true).ok().flatten()
}

/// `(schedule, enabled)` for an editor: the saved windows even while switched off.
pub fn editable_config(value: &Value) -> (Option<Schedule>, bool) {
    let schedule = parse(value, false).ok().flatten();
    let enabled = schedule.is_some() && is_enabled_config(value);
    (schedule, enabled)
}

/// Error message for a config value (None when valid or empty).
pub fn validate(value: &Value) -> Option<String> {
    parse(value, true).err()
}

pub fn to_config(schedule: &Schedule, enabled: bool) -> Value {
    let mut v = json!({
        "windows": schedule.windows.iter().map(|w| json!({"start": format_hhmm(w.start), "end": format_hhmm(w.end)})).collect::<Vec<_>>(),
        "weekdays": schedule.weekdays,
        "timezone": schedule.timezone,
    });
    if !enabled {
        v["enabled"] = json!(false);
    }
    v
}

/// The canonical config of a value ({} when empty or invalid).
pub fn normalize_config(value: &Value) -> Value {
    let (schedule, enabled) = editable_config(value);
    match schedule {
        Some(s) => to_config(&s, enabled),
        None => json!({}),
    }
}

// ---------------------------------------------------------------------------------------------
// Time checks
// ---------------------------------------------------------------------------------------------

fn occurrences(s: &Schedule, moment: DateTime<Utc>) -> Vec<(DateTime<Utc>, DateTime<Utc>)> {
    let zone = resolve_zone(&s.timezone);
    let local_day = zone.local_date(moment);
    let mut found = Vec::new();
    for back in 0..=1i64 {
        let day = local_day - Duration::days(back);
        let wd = day.weekday().num_days_from_monday() as u8;
        if !s.weekdays.contains(&wd) {
            continue;
        }
        for w in &s.windows {
            if back == 1 && !w.wraps() {
                continue;
            }
            let start = zone.at(day, w.start);
            let end_day = if w.wraps() { day + Duration::days(1) } else { day };
            let end = zone.at(end_day, w.end);
            if start <= moment && moment < end {
                found.push((start, end));
            }
        }
    }
    found
}

/// Whether `now` falls inside one of the schedule's windows (start inclusive, end exclusive).
pub fn is_in_window(s: &Schedule, now: DateTime<Utc>) -> bool {
    !occurrences(s, now).is_empty()
}

/// When the window containing `now` ends, following windows that start exactly when it ends. None
/// outside every window.
pub fn next_window_end(s: &Schedule, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let found = occurrences(s, now);
    let mut end = found.iter().map(|(_, e)| *e).max()?;
    for _ in 0..MAX_CHAIN {
        let again = occurrences(s, end);
        match again.iter().map(|(_, e)| *e).max() {
            Some(e) => end = e,
            None => break,
        }
    }
    Some(end)
}

/// The next window start strictly after `now`.
pub fn next_window_start(s: &Schedule, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    let zone = resolve_zone(&s.timezone);
    let local_day = zone.local_date(now);
    let mut best: Option<DateTime<Utc>> = None;
    for delta in -1..9i64 {
        let day = local_day + Duration::days(delta);
        let wd = day.weekday().num_days_from_monday() as u8;
        if !s.weekdays.contains(&wd) {
            continue;
        }
        for w in &s.windows {
            let start = zone.at(day, w.start);
            if start > now && best.map(|b| start < b).unwrap_or(true) {
                best = Some(start);
            }
        }
    }
    best
}

// ---------------------------------------------------------------------------------------------
// Keys
// ---------------------------------------------------------------------------------------------

/// Whether the key's Disable schedule disables it at `now`.
pub fn key_disabled_by_schedule(disable: Option<&Value>, now: DateTime<Utc>) -> bool {
    disable
        .and_then(from_config)
        .map(|s| is_in_window(&s, now))
        .unwrap_or(false)
}

/// Whether the key's Request Queue window is active at `now`.
pub fn key_queued_now(queue: Option<&Value>, now: DateTime<Utc>) -> bool {
    queue
        .and_then(from_config)
        .map(|s| is_in_window(&s, now))
        .unwrap_or(false)
}

/// For a pool's usable keys (each: its queue schedule): None when some key is outside its queue
/// window (or none is queued), else the earliest window end among the queued keys.
pub fn pool_queue_wait_until(
    usable_queues: &[Option<Schedule>],
    now: DateTime<Utc>,
) -> Option<DateTime<Utc>> {
    let mut earliest: Option<DateTime<Utc>> = None;
    let mut any_queued = false;
    for q in usable_queues {
        let Some(s) = q else { return None };
        if !is_in_window(s, now) {
            return None;
        }
        any_queued = true;
        if let Some(end) = next_window_end(s, now) {
            if earliest.map(|e| end < e).unwrap_or(true) {
                earliest = Some(end);
            }
        }
    }
    if any_queued {
        earliest
    } else {
        None
    }
}

// ---------------------------------------------------------------------------------------------
// Display
// ---------------------------------------------------------------------------------------------

/// `"4h 59m"`: hours and two-digit minutes (floored, or rounded up for a time left).
pub fn format_wait(seconds: f64, round_up: bool) -> String {
    let seconds = seconds.max(0.0);
    let minutes = if round_up {
        (seconds / 60.0).ceil() as u64
    } else {
        (seconds / 60.0).floor() as u64
    };
    format!("{}h {:02}m", minutes / 60, minutes % 60)
}

/// `"15:00"` (or `"15:00 Mon"` on another day than `now`) in the zone.
pub fn format_clock(moment: DateTime<Utc>, tz: &str, now: DateTime<Utc>) -> String {
    let zone = resolve_zone(tz);
    let (clock, day, weekday) = match zone {
        Zone::Utc => (
            moment.format("%H:%M").to_string(),
            moment.date_naive(),
            moment.weekday().num_days_from_monday() as usize,
        ),
        Zone::Local => {
            let l = moment.with_timezone(&chrono::Local);
            (l.format("%H:%M").to_string(), l.date_naive(), l.weekday().num_days_from_monday() as usize)
        }
        Zone::Named(t) => {
            let l = moment.with_timezone(&t);
            (l.format("%H:%M").to_string(), l.date_naive(), l.weekday().num_days_from_monday() as usize)
        }
    };
    if day != zone.local_date(now) {
        format!("{clock} {}", WEEKDAY_NAMES[weekday % 7])
    } else {
        clock
    }
}

/// e.g. `"10:00–13:00, 15:00–19:00 (UTC), Mon–Fri"`.
pub fn describe(s: &Schedule) -> String {
    let windows = s
        .windows
        .iter()
        .map(|w| format!("{}–{}", format_hhmm(w.start), format_hhmm(w.end)))
        .collect::<Vec<_>>()
        .join(", ");
    let days = if s.weekdays.len() == 7 {
        "every day".to_string()
    } else {
        s.weekdays
            .iter()
            .map(|d| WEEKDAY_NAMES[(*d as usize) % 7])
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!("{windows} ({}), {days}", s.timezone)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utc(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> DateTime<Utc> {
        Utc.with_ymd_and_hms(y, mo, d, h, mi, 0).unwrap()
    }

    fn deepseek() -> Value {
        json!({
            "windows": [{"start": "01:00", "end": "04:00"}, {"start": "06:00", "end": "10:00"}],
            "weekdays": [0, 1, 2, 3, 4],
            "timezone": "UTC"
        })
    }

    #[test]
    fn window_membership_follows_weekdays_and_ends_exclusively() {
        let s = from_config(&deepseek()).unwrap();
        // Monday 2026-01-05
        assert!(is_in_window(&s, utc(2026, 1, 5, 1, 0)));
        assert!(is_in_window(&s, utc(2026, 1, 5, 3, 59)));
        assert!(!is_in_window(&s, utc(2026, 1, 5, 4, 0)));
        assert!(is_in_window(&s, utc(2026, 1, 5, 8, 0)));
        // Saturday
        assert!(!is_in_window(&s, utc(2026, 1, 10, 2, 0)));
    }

    #[test]
    fn next_end_is_the_window_end() {
        let s = from_config(&deepseek()).unwrap();
        assert_eq!(next_window_end(&s, utc(2026, 1, 5, 2, 30)), Some(utc(2026, 1, 5, 4, 0)));
        assert_eq!(next_window_end(&s, utc(2026, 1, 5, 5, 0)), None);
    }

    #[test]
    fn back_to_back_windows_chain() {
        let v = json!({"windows": [["01:00","02:00"],["02:00","03:00"]], "weekdays": [0,1,2,3,4,5,6], "timezone": "UTC"});
        let s = from_config(&v).unwrap();
        assert_eq!(next_window_end(&s, utc(2026, 1, 5, 1, 30)), Some(utc(2026, 1, 5, 3, 0)));
    }

    #[test]
    fn wrapping_window_counts_on_the_start_weekday() {
        let v = json!({"windows": [{"start": "22:00", "end": "02:00"}], "weekdays": [4], "timezone": "UTC"});
        let s = from_config(&v).unwrap();
        // Friday 2026-01-09 23:00 and Saturday 01:00 are in; Saturday 23:00 is not
        assert!(is_in_window(&s, utc(2026, 1, 9, 23, 0)));
        assert!(is_in_window(&s, utc(2026, 1, 10, 1, 0)));
        assert!(!is_in_window(&s, utc(2026, 1, 10, 23, 0)));
        assert_eq!(next_window_end(&s, utc(2026, 1, 9, 23, 0)), Some(utc(2026, 1, 10, 2, 0)));
    }

    #[test]
    fn equal_start_and_end_is_a_whole_day() {
        let v = json!({"windows": [["00:00","24:00"]], "weekdays": [0], "timezone": "UTC"});
        let s = from_config(&v).unwrap();
        assert!(is_in_window(&s, utc(2026, 1, 5, 12, 0)));
        assert!(is_in_window(&s, utc(2026, 1, 6, 12, 0)) == false);
    }

    #[test]
    fn iana_zone_shifts_the_window() {
        let v = json!({"windows": [{"start": "09:00", "end": "10:00"}], "weekdays": [0,1,2,3,4,5,6], "timezone": "Asia/Tokyo"});
        let s = from_config(&v).unwrap();
        // 09:00 Tokyo = 00:00 UTC
        assert!(is_in_window(&s, utc(2026, 1, 5, 0, 30)));
        assert!(!is_in_window(&s, utc(2026, 1, 5, 9, 30)));
    }

    #[test]
    fn switched_off_schedule_keeps_its_windows_but_is_inactive() {
        let mut v = deepseek();
        v["enabled"] = json!(false);
        assert!(from_config(&v).is_none());
        let (s, enabled) = editable_config(&v);
        assert!(s.is_some() && !enabled);
        assert_eq!(normalize_config(&v)["enabled"], json!(false));
    }

    #[test]
    fn invalid_values_are_reported() {
        assert!(validate(&json!({"windows": [{"start": "25:00", "end": "26:00"}]})).is_some());
        assert!(validate(&json!({"windows": [["01:00","02:00"]], "timezone": "Mars/Base"})).is_some());
        assert!(validate(&json!({})).is_none());
        assert!(validate(&Value::Null).is_none());
    }

    #[test]
    fn json_text_values_parse() {
        let text = Value::String(deepseek().to_string());
        assert!(from_config(&text).is_some());
        assert_eq!(parse_hhmm(&json!("7:05")).unwrap(), 425);
        assert_eq!(format_hhmm(425), "07:05");
    }

    #[test]
    fn pool_waits_only_when_every_usable_key_is_queued() {
        let s = from_config(&deepseek()).unwrap();
        let now = utc(2026, 1, 5, 2, 0);
        assert_eq!(pool_queue_wait_until(&[Some(s.clone())], now), Some(utc(2026, 1, 5, 4, 0)));
        assert_eq!(pool_queue_wait_until(&[Some(s.clone()), None], now), None);
        assert_eq!(pool_queue_wait_until(&[], now), None);
        assert_eq!(pool_queue_wait_until(&[Some(s)], utc(2026, 1, 5, 5, 0)), None);
    }

    #[test]
    fn key_disable_and_queue_checks() {
        let d = deepseek();
        assert!(key_disabled_by_schedule(Some(&d), utc(2026, 1, 5, 2, 0)));
        assert!(!key_disabled_by_schedule(Some(&d), utc(2026, 1, 5, 5, 0)));
        assert!(!key_disabled_by_schedule(None, utc(2026, 1, 5, 2, 0)));
        assert!(key_queued_now(Some(&d), utc(2026, 1, 5, 2, 0)));
    }

    #[test]
    fn display_helpers() {
        assert_eq!(format_wait(4.0 * 3600.0 + 59.0 * 60.0, false), "4h 59m");
        assert_eq!(format_wait(61.0, true), "0h 02m");
        let s = from_config(&deepseek()).unwrap();
        assert_eq!(describe(&s), "01:00–04:00, 06:00–10:00 (UTC), Mon, Tue, Wed, Thu, Fri");
        let now = utc(2026, 1, 5, 12, 0);
        assert_eq!(format_clock(utc(2026, 1, 5, 15, 0), "UTC", now), "15:00");
        assert_eq!(format_clock(utc(2026, 1, 6, 1, 0), "UTC", now), "01:00 Tue");
    }
}
