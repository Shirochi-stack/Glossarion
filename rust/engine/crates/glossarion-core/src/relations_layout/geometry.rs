//! What the layout measures with. Python's own float rules where they differ from Rust's (`hypot`, `sum`,
//! `//`, `%`, `random`): one last digit of difference early on ends in another picture.

use std::collections::HashMap;
use std::f64::consts::PI;

pub type Point = [f64; 2];
/// Width and height.
pub type Size = (f64, f64);
/// Left, top, right, bottom.
pub type Rect = [f64; 4];
pub type Cell = (i64, i64);

pub const TURN: f64 = 2.0 * PI;
pub const BIG: f64 = 1e18;
/// Space kept between two boxes, so text drawn a little wider than estimated still fits.
pub const ROOM_GAP: f64 = 4.0;
/// How far every line stays from a label that is not its own and from a name it does not end at.
pub const LINE_CLEARANCE: f64 = 8.0;

// ─── Python's float arithmetic ──────────────────────────────────────────────

/// `math.hypot` (CPython's `vector_norm`: the squares are added without loss, then one correction).
pub fn hypot(x: f64, y: f64) -> f64 {
    let (x, y) = (x.abs(), y.abs());
    let max = x.max(y);
    if !(1e-290..1e290).contains(&max) {
        return x.hypot(y);
    }
    let exponent = ((max.to_bits() >> 52) & 0x7ff) as i64 - 1022;
    let scale = f64::from_bits(((1023 - exponent) as u64) << 52);
    let square = |a: f64, b: f64| {
        let split = |v: f64| {
            let t = v * 134_217_729.0;
            let high = t - (t - v);
            (high, v - high)
        };
        let product = a * b;
        let ((ah, al), (bh, bl)) = (split(a), split(b));
        (product, ((ah * bh - product) + ah * bl + al * bh) + al * bl)
    };
    let (mut total, mut low1, mut low2) = (1.0, 0.0, 0.0);
    let mut add = |(high, low): (f64, f64)| {
        let next = total + high;
        low1 += low;
        low2 += (total - next) + high;
        total = next;
        total - 1.0 + (low1 + low2)
    };
    add(square(x * scale, x * scale));
    let root = add(square(y * scale, y * scale)).sqrt();
    let rest = add(square(-root, root));
    (root + rest / (2.0 * root)) / scale
}

pub fn distance(p: Point, q: Point) -> f64 {
    hypot(p[0] - q[0], p[1] - q[1])
}

/// `sum()` of floats (Python 3.12: with Neumaier's compensation).
pub fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let mut values = values.into_iter();
    let mut total = values.next().unwrap_or(0.0);
    let mut lost = 0.0;
    for x in values {
        let next = total + x;
        lost += if total.abs() >= x.abs() { (total - next) + x } else { (x - next) + total };
        total = next;
    }
    if lost != 0.0 && lost.is_finite() {
        total += lost;
    }
    total
}

/// `int(x // y)` for a `y` above 0.
pub fn floor_div(x: f64, y: f64) -> i64 {
    let ratio = x / y;
    if (ratio - ratio.round()).abs() > 1e-6 {
        return ratio.floor() as i64;
    }
    let rest = x % y;
    let mut whole = (x - rest) / y;
    if rest < 0.0 {
        whole -= 1.0;
    }
    let floor = whole.floor();
    (if whole - floor > 0.5 { floor + 1.0 } else { floor }) as i64
}

/// `x % (2 * pi)`.
pub fn mod_turn(x: f64) -> f64 {
    let rest = x % TURN;
    if rest < 0.0 {
        rest + TURN
    } else {
        rest
    }
}

/// `x or other` for a float.
pub fn or(x: f64, other: f64) -> f64 {
    if x == 0.0 {
        other
    } else {
        x
    }
}

pub fn low(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::INFINITY, f64::min)
}

pub fn high(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, f64::max)
}

/// `random.Random(seed)`: the Mersenne Twister, seeded as Python does it for a number below 2^32.
pub struct Random {
    state: [u32; 624],
    next: usize,
}

impl Random {
    pub fn new(seed: u32) -> Self {
        let mut state = [0_u32; 624];
        state[0] = 19_650_218;
        for i in 1..624 {
            state[i] = 1_812_433_253_u32.wrapping_mul(state[i - 1] ^ (state[i - 1] >> 30)).wrapping_add(i as u32);
        }
        let mut i = 1;
        let step = |state: &mut [u32; 624], i: &mut usize, factor: u32, plus: u32| {
            let before = state[*i - 1];
            state[*i] = (state[*i] ^ (before ^ (before >> 30)).wrapping_mul(factor)).wrapping_add(plus);
            *i += 1;
            if *i >= 624 {
                state[0] = state[623];
                *i = 1;
            }
        };
        for _ in 0..624 {
            step(&mut state, &mut i, 1_664_525, seed);
        }
        for _ in 0..623 {
            let minus = (i as u32).wrapping_neg();
            step(&mut state, &mut i, 1_566_083_941, minus);
        }
        state[0] = 0x8000_0000;
        Self { state, next: 624 }
    }

    fn word(&mut self) -> u32 {
        if self.next >= 624 {
            for i in 0..624 {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let odd = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + 397) % 624] ^ (y >> 1) ^ odd;
            }
            self.next = 0;
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// `random()`: 0 up to 1.
    pub fn unit(&mut self) -> f64 {
        let a = f64::from(self.word() >> 5);
        let b = f64::from(self.word() >> 6);
        (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
    }

    /// `shuffle()`.
    pub fn shuffle(&mut self, items: &mut [usize]) {
        for i in (1..items.len()).rev() {
            let count = i as u32 + 1;
            let bits = 32 - count.leading_zeros();
            let pick = loop {
                let value = self.word() >> (32 - bits);
                if value < count {
                    break value;
                }
            };
            items.swap(i, pick as usize);
        }
    }
}

// ─── Boxes and lines ────────────────────────────────────────────────────────

/// The box of `size` round `at`, `more` wider on every side.
pub fn rect(at: Point, size: Size, more: f64) -> Rect {
    [at[0] - size.0 / 2.0 - more, at[1] - size.1 / 2.0 - more, at[0] + size.0 / 2.0 + more, at[1] + size.1 / 2.0 + more]
}

/// The box this far to each side of `at`.
pub fn around(at: Point, half_w: f64, half_h: f64) -> Rect {
    [at[0] - half_w, at[1] - half_h, at[0] + half_w, at[1] + half_h]
}

/// Touching edges do not count.
pub fn overlap(a: &Rect, b: &Rect) -> bool {
    a[2].min(b[2]) > a[0].max(b[0]) && a[3].min(b[3]) > a[1].max(b[1])
}

/// The point `t` of the way from `p` to `q`.
pub fn along(p: Point, q: Point, t: f64) -> Point {
    [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t]
}

pub fn unit(dx: f64, dy: f64) -> Point {
    let length = hypot(dx, dy);
    if length > 1e-9 {
        [dx / length, dy / length]
    } else {
        [1.0, 0.0]
    }
}

/// How far a box of `size` reaches from its centre in the direction `(cos, sin)`.
pub fn reach(cos: f64, sin: f64, size: Size) -> f64 {
    cos.abs() * size.0 / 2.0 + sin.abs() * size.1 / 2.0
}

/// Width and height of what `boxes` cover; with a `centre`, of the area centred on it that holds them all.
pub fn centred_size(boxes: &[Rect], centre: Option<Point>) -> Size {
    let (x0, y0) = (low(boxes.iter().map(|b| b[0])), low(boxes.iter().map(|b| b[1])));
    let (x1, y1) = (high(boxes.iter().map(|b| b[2])), high(boxes.iter().map(|b| b[3])));
    match centre {
        None => (x1 - x0, y1 - y0),
        Some([cx, cy]) => (2.0 * (cx - x0).max(x1 - cx), 2.0 * (cy - y0).max(y1 - cy)),
    }
}

/// Lowest x, highest x, lowest y, highest y.
pub fn limits(points: &[Point]) -> (f64, f64, f64, f64) {
    (
        low(points.iter().map(|p| p[0])),
        high(points.iter().map(|p| p[0])),
        low(points.iter().map(|p| p[1])),
        high(points.iter().map(|p| p[1])),
    )
}

/// Width and height the points cover.
pub fn span(points: &[Point]) -> Size {
    let (x0, x1, y0, y1) = limits(points);
    (x1 - x0, y1 - y0)
}

/// Every point `factor` times as far from the middle: boxes keep their size, so every gap grows.
pub fn scale_up(points: &mut [Point], factor: f64) {
    let (x0, x1, y0, y1) = limits(points);
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    for p in points {
        *p = [cx + (p[0] - cx) * factor, cy + (p[1] - cy) * factor];
    }
}

/// The grid cells the line passes through, in order.
pub fn cells_along(p: Point, q: Point, cell: f64) -> Vec<Cell> {
    let of = |v: f64| (v / cell).floor() as i64;
    let (mut gx, mut gy) = (of(p[0]), of(p[1]));
    let steps = (of(q[0]) - gx).abs() + (of(q[1]) - gy).abs();
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let first = |g: i64, start: f64, d: f64| {
        if d == 0.0 {
            BIG
        } else {
            ((g + i64::from(d > 0.0)) as f64 * cell - start) / d
        }
    };
    let each = |d: f64| if d == 0.0 { BIG } else { cell / d.abs() };
    let (mut next_x, mut next_y) = (first(gx, p[0], dx), first(gy, p[1], dy));
    let mut cells = vec![(gx, gy)];
    for _ in 0..steps {
        if next_x < next_y {
            gx += if dx > 0.0 { 1 } else { -1 };
            next_x += each(dx);
        } else {
            gy += if dy > 0.0 { 1 } else { -1 };
            next_y += each(dy);
        }
        cells.push((gx, gy));
    }
    cells
}

/// `cells` and the ring of cells round them, each once.
pub fn with_ring(cells: &[Cell]) -> Vec<Cell> {
    let mut near: Vec<Cell> = Vec::with_capacity(cells.len() * 9);
    for (gx, gy) in cells {
        for ox in -1..=1 {
            for oy in -1..=1 {
                near.push((gx + ox, gy + oy));
            }
        }
    }
    near.sort_unstable();
    near.dedup();
    near
}

/// The cells a box covers, with `ring` more all round.
pub fn cells_of(rect: &Rect, cell: f64, ring: i64) -> Vec<Cell> {
    let at = |i: usize| floor_div(rect[i], cell);
    let (y0, y1) = (at(1) - ring, at(3) + ring);
    (at(0) - ring..=at(2) + ring).flat_map(|gx| (y0..=y1).map(move |gy| (gx, gy))).collect()
}

/// What is filed under grid cells.
pub type Grid = HashMap<Cell, Vec<usize>>;

/// Everything filed in `cells`, in order and each once.
pub fn filed(grid: &Grid, cells: &[Cell]) -> Vec<usize> {
    let mut found: Vec<usize> = cells.iter().filter_map(|cell| grid.get(cell)).flatten().copied().collect();
    found.sort_unstable();
    found.dedup();
    found
}

/// Boxes filed in a grid, to find what a box overlaps quickly.
pub struct BoxGrid {
    cell: f64,
    pub cells: Grid,
    pub boxes: Vec<Rect>,
}

impl BoxGrid {
    pub fn new(cell: f64) -> Self {
        Self { cell: cell.max(1.0), cells: Grid::new(), boxes: Vec::new() }
    }

    pub fn add(&mut self, rect: Rect) {
        for cell in cells_of(&rect, self.cell, 0) {
            self.cells.entry(cell).or_default().push(self.boxes.len());
        }
        self.boxes.push(rect);
    }

    /// The boxes `rect` overlaps, in the order they were added.
    pub fn hits(&self, rect: &Rect) -> Vec<usize> {
        let mut found = filed(&self.cells, &cells_of(rect, self.cell, 0));
        found.retain(|i| overlap(rect, &self.boxes[*i]));
        found
    }
}

/// What the clearance tests need of a line: its bounding box, unit normal and offset along that normal.
#[derive(Debug, Clone, Copy)]
pub struct Line {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    nx: f64,
    ny: f64,
    across: f64,
}

impl Line {
    pub fn new(p: Point, q: Point) -> Self {
        let [nx, ny] = unit(-(q[1] - p[1]), q[0] - p[0]);
        Self {
            x0: p[0].min(q[0]),
            x1: p[0].max(q[0]),
            y0: p[1].min(q[1]),
            y1: p[1].max(q[1]),
            nx,
            ny,
            across: nx * p[0] + ny * p[1],
        }
    }

    /// Its bounding box lies outside `area`.
    pub fn misses(&self, area: &Rect) -> bool {
        self.x1 < area[0] || self.x0 > area[2] || self.y1 < area[1] || self.y0 > area[3]
    }

    /// A box of these half sizes centred on `at` comes within the clearance of the line.
    pub fn near(&self, at: Point, half_w: f64, half_h: f64) -> bool {
        let (w, h) = (half_w + LINE_CLEARANCE, half_h + LINE_CLEARANCE);
        let [x, y] = at;
        if x <= self.x0 - w || x >= self.x1 + w || y <= self.y0 - h || y >= self.y1 + h {
            return false;
        }
        (self.nx * x + self.ny * y - self.across).abs() < self.nx.abs() * w + self.ny.abs() * h
    }

    /// Where along `p + t * d` a box of these half sizes comes within the clearance of the line.
    pub fn interval(&self, p: Point, d: Point, half_w: f64, half_h: f64) -> Option<(f64, f64)> {
        let (w, h) = (half_w + LINE_CLEARANCE, half_h + LINE_CLEARANCE);
        let reach = self.nx.abs() * w + self.ny.abs() * h;
        let start = self.nx * p[0] + self.ny * p[1] - self.across;
        let end = start + self.nx * d[0] + self.ny * d[1];
        if (start >= reach && end >= reach) || (start <= -reach && end <= -reach) {
            return None;
        }
        inside([
            (d[0], self.x1 + w - p[0]),
            (-d[0], w - self.x0 + p[0]),
            (d[1], self.y1 + h - p[1]),
            (-d[1], h - self.y0 + p[1]),
            (end - start, reach - start),
            (start - end, reach + start),
        ])
    }

    /// `interval` as the room pass works it out (the last digits differ from the placing's).
    pub fn room_interval(&self, p: Point, d: Point, half_w: f64, half_h: f64) -> Option<(f64, f64)> {
        let (w, h) = (half_w + LINE_CLEARANCE, half_h + LINE_CLEARANCE);
        let end = [p[0] + d[0], p[1] + d[1]];
        if p[0].max(end[0]) <= self.x0 - w
            || p[0].min(end[0]) >= self.x1 + w
            || p[1].max(end[1]) <= self.y0 - h
            || p[1].min(end[1]) >= self.y1 + h
        {
            return None;
        }
        let (nx, ny) = (self.nx, self.ny);
        let reach = nx.abs() * w + ny.abs() * h;
        let start = nx * p[0] + ny * p[1] - self.across;
        let last = start + nx * d[0] + ny * d[1];
        if (start >= reach && last >= reach) || (start <= -reach && last <= -reach) {
            return None;
        }
        let plane = |mx: f64, my: f64, s: f64| (mx * d[0] + my * d[1], s - (mx * p[0] + my * p[1]));
        inside([
            plane(1.0, 0.0, self.x1 + w),
            plane(-1.0, 0.0, w - self.x0),
            plane(0.0, 1.0, self.y1 + h),
            plane(0.0, -1.0, h - self.y0),
            plane(nx, ny, self.across + reach),
            plane(-nx, -ny, reach - self.across),
        ])
    }
}

/// The part of 0..1 where `k * t <= r` holds for every `(k, r)`.
fn inside<const N: usize>(planes: [(f64, f64); N]) -> Option<(f64, f64)> {
    let (mut lo, mut hi) = (0.0, 1.0);
    for (k, r) in planes {
        if -1e-12 < k && k < 1e-12 {
            if r < 0.0 {
                return None;
            }
            continue;
        }
        let v = r / k;
        if k > 0.0 {
            if v < hi {
                hi = v;
            }
        } else if v > lo {
            lo = v;
        }
        if lo >= hi {
            return None;
        }
    }
    Some((lo, hi))
}

/// Where along `p + t * d` a box of these half sizes overlaps `rect`.
pub fn box_interval(p: Point, d: Point, rect: &Rect, half_w: f64, half_h: f64) -> Option<(f64, f64)> {
    let end = [p[0] + d[0], p[1] + d[1]];
    if p[0].max(end[0]) <= rect[0] - half_w
        || p[0].min(end[0]) >= rect[2] + half_w
        || p[1].max(end[1]) <= rect[1] - half_h
        || p[1].min(end[1]) >= rect[3] + half_h
    {
        return None;
    }
    let plane = |mx: f64, my: f64, s: f64| (mx * d[0] + my * d[1], s - (mx * p[0] + my * p[1]));
    inside([
        plane(1.0, 0.0, rect[2] + half_w),
        plane(-1.0, 0.0, half_w - rect[0]),
        plane(0.0, 1.0, rect[3] + half_h),
        plane(0.0, -1.0, half_h - rect[1]),
    ])
}

/// The stretches of 0..1 outside every interval, `margin` narrower at both ends.
pub fn free_stretches(taken: &[(f64, f64)], margin: f64) -> Vec<(f64, f64)> {
    let mut taken = taken.to_vec();
    taken.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
    let mut free = Vec::new();
    let mut start = 0.0;
    for (lo, hi) in taken {
        if lo > start {
            free.push((start, lo));
        }
        if hi > start {
            start = hi;
        }
    }
    if start < 1.0 {
        free.push((start, 1.0));
    }
    free.retain(|(lo, hi)| hi - lo > 2.0 * margin);
    free.iter().map(|(lo, hi)| (lo + margin, hi - margin)).collect()
}

/// The spot nearest the end of its stretch that a label takes: half a pixel inside, so that measuring
/// again finds it free too.
pub fn spot_near_end(free: &[(f64, f64)], length: f64, from_start: bool) -> Option<f64> {
    let inside = 0.5 / length.max(1.0);
    if from_start {
        free.first().map(|(lo, hi)| (lo + inside).min((lo + hi) / 2.0))
    } else {
        free.last().map(|(lo, hi)| (hi - inside).max((lo + hi) / 2.0))
    }
}

/// A spot in 0..1 outside every interval: `prefer` while it is free, else the one nearest the middle;
/// with none free, the spot the fewest cover, and which those are.
pub fn choose_spot(taken: &[(f64, f64)], margin: f64, prefer: Option<f64>) -> (f64, Vec<usize>) {
    let free = free_stretches(taken, margin);
    if let Some(t) = prefer.filter(|t| free.iter().any(|(lo, hi)| lo <= t && t <= hi)) {
        return (t, Vec::new());
    }
    let nearest = free.iter().map(|(lo, hi)| 0.5_f64.max(*lo).min(*hi));
    if let Some(t) = nearest.min_by(|a, b| (a - 0.5).abs().total_cmp(&(b - 0.5).abs()).then(a.total_cmp(b))) {
        return (t, Vec::new());
    }
    let mut events: Vec<(f64, i32)> = taken.iter().flat_map(|(lo, hi)| [(*lo, 1), (*hi, -1)]).collect();
    events.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    events.push((1.0, 0));
    let mut depth = taken.iter().filter(|(lo, _)| *lo <= 0.0).count() as i32;
    let mut best: Option<(i32, f64, f64)> = None;
    let mut previous = 0.0;
    for (value, change) in events {
        let value = value.clamp(0.0, 1.0);
        if value > previous {
            let t = 0.5_f64.max(previous).min(value);
            let off = (t - 0.5).abs();
            if best.is_none_or(|(d, o, _)| (depth, off) < (d, o)) {
                best = Some((depth, off, t));
            }
            previous = value;
        }
        if value > 0.0 {
            depth += change;
        }
    }
    let t = best.map_or(0.5, |b| b.2);
    let covers = |i: &usize| taken[*i].0 < t && t < taken[*i].1;
    (t, (0..taken.len()).filter(covers).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    // from Python 3.12: random.Random(seed)
    #[test]
    fn random_numbers_are_pythons() {
        let mut rng = Random::new(0);
        assert_eq!(rng.unit(), 0.8444218515250481);
        assert_eq!(rng.unit(), 0.7579544029403025);
        let mut order: Vec<usize> = (0..10).collect();
        Random::new(3).shuffle(&mut order);
        assert_eq!(order, [1, 5, 6, 0, 9, 4, 7, 2, 8, 3]);
    }

    #[test]
    fn sums_and_divisions_are_pythons() {
        assert_eq!(sum([0.1; 10]), 1.0);
        assert_eq!([floor_div(-7.5, 2.5), floor_div(0.3, 0.1), floor_div(0.6, 0.2), floor_div(-1e-20, 5.0)], [-3, 2, 2, -1]);
        assert_eq!(hypot(3.3, 7.7).to_bits(), 0x4020_c134_12e3_9271);
    }
}
