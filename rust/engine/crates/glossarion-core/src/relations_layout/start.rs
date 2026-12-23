//! Where names start from before room is made for their boxes and labels: a seeded force layout, rings or
//! a tree round one name, and leaves fanned out round theirs.

use super::geometry::*;
use super::Picture;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Rings with more names keep their order (ordering costs the square of the count).
const RING_ORDER_MAX: usize = 200;
/// Names on the first ring that are related to each other sit at 1, 1 + this and 1 + twice this times the
/// ring's distance, in turn.
const RING_STAGGER: f64 = 0.3;
/// The widest wedge a name on the first ring shares out among the names hanging from it: a full turn would
/// take its lines through the focus.
const WEDGE_MAX: f64 = 1.5 * PI;
/// A name's children fan out over at most this share of the full turn, away from its parent.
const FAN_SHARE: f64 = 0.8;
/// Children related to other children sit at least this many times as far out as those without.
const TREE_OUTER: f64 = 1.25;
/// Up to this many names the force layout is tried several times and the tidiest one kept.
const REFINED_MAX_NODES: usize = 40;
const REFINED_ROUNDS: usize = 200;
const REFINED_BUDGET: usize = 300_000;
const REFINED_MAX_TRIES: usize = 8;
const UNTANGLE_MAX_EDGES: usize = 60;
const UNTANGLE_TRIES: usize = 2;
/// A name with at least this many relations that have no other relation fans them out.
const FAN_MIN: usize = 4;

pub struct Rings<'a> {
    pub focus: usize,
    pub spacing: f64,
    /// The label sizes of the focus's lines, by the name at their other end.
    pub spokes: &'a HashMap<usize, Size>,
    /// Names past the first ring sit in the wedge of the name they hang from, else evenly round their ring.
    pub wedges: bool,
}

/// `_plain_layout`: rings round a focus, else the force layout, inside `width` x `height`.
pub fn plain_layout(g: &Picture, width: f64, height: f64, rings: Option<Rings>, spacing: f64) -> Vec<Point> {
    let n = g.len();
    if n == 1 {
        return vec![[width / 2.0, height / 2.0]];
    }
    if let Some(rings) = rings {
        return radial_layout(g, width, height, rings);
    }
    let points = if n <= REFINED_MAX_NODES { refined_layout(g, width, height) } else { force_grid(g, width, height, spacing) };
    fit(&points, width, height)
}

fn fit(points: &[Point], width: f64, height: f64) -> Vec<Point> {
    let margin = width.min(height) * 0.08;
    let (x0, x1, y0, y1) = limits(points);
    let scale = [((width - 2.0 * margin).max(1e-9), x1 - x0), ((height - 2.0 * margin).max(1e-9), y1 - y0)]
        .iter()
        .filter(|(_, span)| *span > 1e-9)
        .map(|(room, span)| room / span)
        .fold(f64::INFINITY, f64::min);
    let scale = if scale.is_finite() { scale } else { 0.0 };
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let at = |v: f64, centre: f64, size: f64| (size / 2.0 + (v - centre) * scale).max(0.0).min(size);
    points.iter().map(|p| [at(p[0], cx, width), at(p[1], cy, height)]).collect()
}

/// The force layout of more than 40 names: only names near each other repel. With `spacing` two
/// well-connected names pull less and push more, so their lines are long enough for labels.
fn force_grid(g: &Picture, width: f64, height: f64, spacing: f64) -> Vec<Point> {
    let n = g.len();
    let mut rng = Random::new(0);
    let k = (width * height / n as f64).sqrt();
    let radius = width.min(height) * 0.4;
    let (cx, cy) = (width / 2.0, height / 2.0);
    let mut at: Vec<Point> = (0..n)
        .map(|i| {
            let theta = TURN * i as f64 / n as f64;
            let jitter = 0.85 + 0.3 * rng.unit();
            [cx + radius * jitter * theta.cos(), cy + radius * jitter * theta.sin()]
        })
        .collect();
    let rounds = match n {
        0..=100 => 60,
        101..=400 => 40,
        _ => 25,
    };
    let mut temperature = width.min(height) / 10.0;
    let cooling = temperature / (rounds + 1) as f64;
    let cell = 2.0 * k;
    let (k2, cutoff2) = (k * k, cell * cell);
    let gravity = 0.02;
    let weight: Vec<f64> = g
        .near
        .iter()
        .map(|lines| if spacing > 0.0 { (lines.len() as f64 + 1.0).powf(0.75) } else { 1.0 })
        .collect();
    for _ in 0..rounds {
        let mut moves = vec![[0.0, 0.0]; n];
        let mut index: HashMap<Cell, usize> = HashMap::new();
        let mut cells: Vec<(Cell, Vec<usize>)> = Vec::new();
        for (i, p) in at.iter().enumerate() {
            let key = (floor_div(p[0], cell), floor_div(p[1], cell));
            let slot = *index.entry(key).or_insert(cells.len());
            if slot == cells.len() {
                cells.push((key, Vec::new()));
            }
            cells[slot].1.push(i);
        }
        for ((gx, gy), members) in &cells {
            let mut neighbours: Vec<usize> = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    neighbours.extend(index.get(&(gx + dx, gy + dy)).into_iter().flat_map(|slot| &cells[*slot].1));
                }
            }
            for v in members {
                for u in neighbours.iter().filter(|u| *u != v) {
                    let (mut dx, mut dy) = (at[*v][0] - at[*u][0], at[*v][1] - at[*u][1]);
                    let mut d2 = dx * dx + dy * dy;
                    if d2 > cutoff2 {
                        continue;
                    }
                    if d2 < 1e-6 {
                        (dx, dy) = (rng.unit() - 0.5, rng.unit() - 0.5);
                        d2 = dx * dx + dy * dy + 1e-6;
                    }
                    let factor = k2 / d2 * weight[*u];
                    moves[*v][0] += dx * factor;
                    moves[*v][1] += dy * factor;
                }
            }
        }
        for (a, b) in &g.edges {
            let (dx, dy) = (at[*a][0] - at[*b][0], at[*a][1] - at[*b][1]);
            let force = or((dx * dx + dy * dy).sqrt(), 1e-3) / (k * weight[*a].min(weight[*b]));
            let (fx, fy) = (dx * force, dy * force);
            moves[*a][0] -= fx;
            moves[*a][1] -= fy;
            moves[*b][0] += fx;
            moves[*b][1] += fy;
        }
        for (p, [mx, my]) in at.iter_mut().zip(moves) {
            let [mut x, mut y] = *p;
            let dx = mx + (cx - x) * gravity * k / 10.0;
            let dy = my + (cy - y) * gravity * k / 10.0;
            let length = (dx * dx + dy * dy).sqrt();
            if length > 1e-9 {
                let limited = length.min(temperature);
                x += dx / length * limited;
                y += dy / length * limited;
            }
            *p = [x.max(0.0).min(width), y.max(0.0).min(height)];
        }
        temperature = (temperature - cooling).max(1.0);
    }
    at
}

/// The force layout of a few names, where every pair repels.
fn force_all(g: &Picture, width: f64, height: f64, rng: &mut Random) -> Vec<Point> {
    let n = g.len();
    // separate groups only push each other away at close range, so they end up side by side
    let mut group: Vec<usize> = (0..n).collect();
    let root = |group: &mut [usize], mut i: usize| {
        while group[i] != i {
            group[i] = group[group[i]];
            i = group[i];
        }
        i
    };
    for (i, j) in &g.edges {
        let to = root(&mut group, *j);
        let from = root(&mut group, *i);
        group[from] = to;
    }
    let groups: Vec<usize> = (0..n).map(|i| root(&mut group, i)).collect();
    let k = (width * height / n as f64).sqrt();
    let k2 = k * k;
    // the system's pow, as in Python: x * x differs in the last digit now and then
    let apart2 = (1.3 * k).powf(std::hint::black_box(2.0));
    let (cx, cy) = (width / 2.0, height / 2.0);
    let radius = width.min(height) * 0.4;
    let mut order: Vec<usize> = (0..n).collect();
    rng.shuffle(&mut order);
    let mut at = vec![[0.0, 0.0]; n];
    for (slot, i) in order.into_iter().enumerate() {
        let theta = TURN * slot as f64 / n as f64;
        let jitter = 0.85 + 0.3 * rng.unit();
        at[i] = [cx + radius * jitter * theta.cos(), cy + radius * jitter * theta.sin()];
    }
    let mut temperature = width.min(height) / 8.0;
    let cooling = temperature / (REFINED_ROUNDS + 1) as f64;
    for _ in 0..REFINED_ROUNDS {
        let mut moves = vec![[0.0, 0.0]; n];
        for i in 0..n {
            for j in i + 1..n {
                let (mut dx, mut dy) = (at[i][0] - at[j][0], at[i][1] - at[j][1]);
                let mut d2 = dx * dx + dy * dy;
                if d2 > apart2 && groups[i] != groups[j] {
                    continue;
                }
                if d2 < 1e-6 {
                    (dx, dy) = (rng.unit() - 0.5, rng.unit() - 0.5);
                    d2 = dx * dx + dy * dy + 1e-6;
                }
                let factor = k2 / d2;
                let (fx, fy) = (dx * factor, dy * factor);
                moves[i][0] += fx;
                moves[i][1] += fy;
                moves[j][0] -= fx;
                moves[j][1] -= fy;
            }
        }
        for (i, j) in &g.edges {
            let (dx, dy) = (at[*i][0] - at[*j][0], at[*i][1] - at[*j][1]);
            // weaker between two well-connected names: their lines stay long enough to carry labels
            let shared = g.near[*i].len().min(g.near[*j].len()) as f64;
            let force = or((dx * dx + dy * dy).sqrt(), 1e-3) / (k * shared.sqrt());
            let (fx, fy) = (dx * force, dy * force);
            moves[*i][0] -= fx;
            moves[*i][1] -= fy;
            moves[*j][0] += fx;
            moves[*j][1] += fy;
        }
        for (p, [mx, my]) in at.iter_mut().zip(moves) {
            let (dx, dy) = (mx + (cx - p[0]), my + (cy - p[1]));
            let length = (dx * dx + dy * dy).sqrt();
            if length > 1e-9 {
                let limited = length.min(temperature);
                p[0] += dx / length * limited;
                p[1] += dy / length * limited;
            }
        }
        temperature = (temperature - cooling).max(1.0);
    }
    // names are drawn as wide boxes: keep every pair a box apart (more so side by side)
    let near = 0.6 * k;
    for _ in 0..40 {
        let mut moved = false;
        for i in 0..n {
            for j in i + 1..n {
                let (mut dx, mut dy) = ((at[i][0] - at[j][0]) / 1.6, at[i][1] - at[j][1]);
                let mut dist = (dx * dx + dy * dy).sqrt();
                if dist >= near {
                    continue;
                }
                if dist < 1e-6 {
                    (dx, dy, dist) = (rng.unit() - 0.5, rng.unit() - 0.5, 1.0);
                }
                let push = (near - dist) / dist / 2.0;
                at[i][0] += dx * push * 1.6;
                at[i][1] += dy * push;
                at[j][0] -= dx * push * 1.6;
                at[j][1] -= dy * push;
                moved = true;
            }
        }
        if !moved {
            break;
        }
    }
    at
}

fn cross(p1: Point, p2: Point, p3: Point, p4: Point) -> bool {
    let side = |a: Point, b: Point, c: Point| (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0.0;
    side(p3, p4, p1) != side(p3, p4, p2) && side(p1, p2, p3) != side(p1, p2, p4)
}

fn segment_distance(p: Point, a: Point, b: Point) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let length2 = dx * dx + dy * dy;
    if length2 < 1e-12 {
        return distance(p, a);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length2).max(0.0).min(1.0);
    hypot(p[0] - (a[0] + t * dx), p[1] - (a[1] + t * dy))
}

fn mean_length(at: &[Point], edges: &[(usize, usize)]) -> f64 {
    if edges.is_empty() {
        return 0.0;
    }
    sum(edges.iter().map(|(a, b)| distance(at[*a], at[*b]))) / edges.len() as f64
}

/// How hard a layout is to read: crossing lines, lines through a name, names too close.
fn untidiness(at: &[Point], edges: &[(usize, usize)]) -> f64 {
    let mut unit = mean_length(at, edges);
    if unit <= 1e-9 {
        let (w, h) = span(at);
        unit = w.max(h).max(1.0) / (at.len() as f64).sqrt().max(1.0);
    }
    let mut score = 0.0;
    for (i, (a, b)) in edges.iter().enumerate() {
        for (c, d) in &edges[i + 1..] {
            if a != c && a != d && b != c && b != d && cross(at[*a], at[*b], at[*c], at[*d]) {
                score += 1.0;
            }
        }
        for (node, p) in at.iter().enumerate() {
            if node != *a && node != *b && segment_distance(*p, at[*a], at[*b]) < 0.22 * unit {
                score += 2.0;
            }
        }
    }
    for (i, p) in at.iter().enumerate() {
        score += 1.5 * at[i + 1..].iter().filter(|q| distance(*p, **q) < 0.45 * unit).count() as f64;
    }
    score
}

/// Moves one name at a time to a nearby spot where its lines cross fewer others.
fn untangle(at: &mut [Point], g: &Picture) {
    let edges = &g.edges;
    if at.len() < 4 || edges.len() < 2 || edges.len() > UNTANGLE_MAX_EDGES {
        return;
    }
    let unit = mean_length(at, edges);
    if unit <= 1e-9 {
        return;
    }
    let own: Vec<Vec<usize>> = g.lines.iter().map(|lines| lines.iter().map(|(_, other)| *other).collect()).collect();
    let (x0, x1, y0, y1) = limits(at);
    let cost = |at: &[Point], node: usize, point: Point| {
        let mut cost = 0.0;
        for other in &own[node] {
            let end = at[*other];
            if distance(point, end) < 0.6 * unit {
                cost += 3.0; // too short to carry its label
            }
            for (c, d) in edges {
                let apart = node != *c && node != *d && other != c && other != d;
                if apart && cross(point, end, at[*c], at[*d]) {
                    cost += 1.0;
                }
            }
            for (third, spot) in at.iter().enumerate() {
                if third != node && third != *other && segment_distance(*spot, point, end) < 0.22 * unit {
                    cost += 2.0;
                }
            }
        }
        for (a, b) in edges {
            if node != *a && node != *b && segment_distance(point, at[*a], at[*b]) < 0.22 * unit {
                cost += 2.0;
            }
        }
        for (third, spot) in at.iter().enumerate() {
            if third != node && hypot((point[0] - spot[0]) / 1.6, point[1] - spot[1]) < 0.45 * unit {
                cost += 3.0;
            }
        }
        cost
    };
    let ring: Vec<Point> = (0..12).map(|i| TURN * f64::from(i) / 12.0).map(|a| [a.cos(), a.sin()]).collect();
    let mut order: Vec<usize> = (0..at.len()).filter(|i| !own[*i].is_empty()).collect();
    order.sort_by_key(|i| std::cmp::Reverse(own[*i].len()));
    for _ in 0..3 {
        let mut improved = false;
        for node in order.iter().copied() {
            let here = at[node];
            let mut best = (cost(at, node, here), None);
            if best.0 <= 0.0 {
                continue;
            }
            let count = own[node].len() as f64;
            let centre = [
                sum(own[node].iter().map(|other| at[*other][0])) / count,
                sum(own[node].iter().map(|other| at[*other][1])) / count,
            ];
            let mut spots = vec![centre];
            for radius in [0.35, 0.7, 1.1] {
                spots.extend(ring.iter().map(|u| [centre[0] + u[0] * radius * unit, centre[1] + u[1] * radius * unit]));
            }
            spots.extend(ring.iter().map(|u| [here[0] + u[0] * 0.5 * unit, here[1] + u[1] * 0.5 * unit]));
            for spot in spots {
                if spot[0] < x0 || spot[0] > x1 || spot[1] < y0 || spot[1] > y1 {
                    continue;
                }
                let value = cost(at, node, spot);
                if value < best.0 {
                    best = (value, Some(spot));
                }
            }
            if let Some(spot) = best.1 {
                at[node] = spot;
                improved = true;
            }
        }
        if !improved {
            break;
        }
    }
}

/// The tidiest of several force layouts.
fn refined_layout(g: &Picture, width: f64, height: f64) -> Vec<Point> {
    let n = g.len();
    let pairs = (n * (n - 1) / 2).max(1);
    let tries = (REFINED_BUDGET / (REFINED_ROUNDS * pairs)).clamp(1, REFINED_MAX_TRIES);
    let mut scored: Vec<(f64, Vec<Point>)> = Vec::new();
    for attempt in 0..tries {
        let at = force_all(g, width, height, &mut Random::new(attempt as u32));
        let score = untidiness(&at, &g.edges);
        if score == 0.0 {
            return at;
        }
        scored.push((score, at));
    }
    scored.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best = (scored[0].0, 0);
    for (i, (_, at)) in scored.iter_mut().enumerate().take(UNTANGLE_TRIES) {
        untangle(at, g);
        let score = untidiness(at, &g.edges);
        if score < best.0 {
            best = (score, i);
        }
    }
    scored.swap_remove(best.1).1
}

// ─── Rings ──────────────────────────────────────────────────────────────────

/// `members` in an order round the ring where names related to each other sit side by side.
fn ring_order(members: Vec<usize>, g: &Picture) -> Vec<usize> {
    if members.len() > RING_ORDER_MAX {
        return members;
    }
    let mut left: HashSet<usize> = members.iter().copied().collect();
    let links: HashMap<usize, Vec<usize>> = members
        .iter()
        .map(|node| (*node, g.near[*node].iter().filter(|o| left.contains(o) && *o != node).copied().collect()))
        .collect();
    let mut order: Vec<usize> = Vec::new();
    while !left.is_empty() {
        let open = |node: &usize| links[node].iter().filter(|other| left.contains(other)).count();
        let run = order.last().is_some_and(|last| open(last) > 0);
        let recent = if run { &order[order.len().saturating_sub(3)..] } else { &[] };
        let key = |node: &usize| {
            let weight = |other: &usize| match recent.contains(other) {
                true => 1 + usize::from(recent.last() == Some(other)),
                false => 0,
            };
            (links[node].iter().map(weight).sum::<usize>(), open(node))
        };
        let mut pick: Option<((usize, usize), usize)> = None;
        for node in members.iter().filter(|node| left.contains(node)) {
            let value = key(node);
            if pick.is_none_or(|(best, _)| value > best) {
                pick = Some((value, *node));
            }
        }
        let Some((_, node)) = pick else { break };
        order.push(node);
        left.remove(&node);
    }
    order
}

/// Directions round a name for its lines, and the angle from each to the next: as wide as their labels
/// need, and at least as wide as what hangs below the two (`shares`).
fn spread_spokes(start: f64, sizes: &[Size], shares: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let count = sizes.len();
    let mut thetas: Vec<f64> = (0..count).map(|i| start + TURN * i as f64 / count as f64).collect();
    if count < 2 {
        return (thetas, vec![TURN; count]);
    }
    let mut gaps = Vec::new();
    for _ in 0..6 {
        let need_of = |(theta, size): (&f64, &Size)| reach(theta.sin(), theta.cos(), *size) + LINE_CLEARANCE;
        let sideways: Vec<f64> = thetas.iter().zip(sizes).map(need_of).collect();
        let unit = sum(sideways.iter().copied()) / count as f64;
        let need: Vec<f64> = (0..count)
            .map(|i| {
                let next = (i + 1) % count;
                sideways[i].max(sideways[next]).max(unit * (shares[i] + shares[next]) as f64 / 2.0)
            })
            .collect();
        let total = sum(need.iter().copied());
        gaps = need.iter().map(|value| TURN * value / total).collect();
        let first = thetas[0];
        thetas = vec![first];
        for gap in &gaps[..count - 1] {
            thetas.push(thetas[thetas.len() - 1] + gap);
        }
    }
    (thetas, gaps)
}

/// The focus in the centre, the others on rings by their distance from it.
fn radial_layout(g: &Picture, width: f64, height: f64, opts: Rings) -> Vec<Point> {
    let Rings { focus, spacing, spokes, wedges } = opts;
    let n = g.len();
    let mut depth: Vec<Option<usize>> = vec![None; n];
    let mut parent = vec![focus; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    depth[focus] = Some(0);
    let mut order = vec![focus];
    let mut next = 0;
    while next < order.len() {
        let node = order[next];
        next += 1;
        for other in &g.near[node] {
            if depth[*other].is_none() {
                depth[*other] = depth[node].map(|d| d + 1);
                parent[*other] = node;
                children[node].push(*other);
                order.push(*other);
            }
        }
    }
    let related = order.iter().filter_map(|i| depth[*i]).max().unwrap_or(0);
    let mut rings: Vec<Vec<usize>> = vec![Vec::new(); related];
    for node in &order[1..] {
        rings[depth[*node].unwrap_or(1) - 1].push(*node);
    }
    let mut below = vec![1_usize; n];
    for node in order.iter().rev() {
        below[*node] = 1 + children[*node].iter().map(|child| below[*child]).sum::<usize>();
    }
    let unreachable: Vec<usize> = (0..n).filter(|i| depth[*i].is_none()).collect();
    if !unreachable.is_empty() {
        rings.push(unreachable);
    }
    let step = if rings.is_empty() { 0.0 } else { width.min(height) / 2.0 * 0.88 / rings.len() as f64 };
    let (cx, cy) = (width / 2.0, height / 2.0);
    let mut wedge: Vec<Option<(f64, f64)>> = vec![None; n];
    let start_of = |wedge: &[Option<(f64, f64)>], node: usize| wedge[node].map_or(0.0, |w| w.0);
    let mut angle: Vec<f64> = vec![0.0; n];
    let mut at = vec![[cx, cy]; n];
    let mut previous = 0.0;
    let mut alone = None; // the only name on the first ring
    for (i, mut members) in rings.into_iter().enumerate() {
        let ring = i + 1;
        let count = members.len();
        let outside = ring > related;
        let evenly = |count: usize| -> Vec<f64> {
            let offset = (PI / count as f64) * (ring % 2) as f64;
            (0..count).map(|k| offset + TURN * k as f64 / count as f64).collect()
        };
        let thetas: Vec<f64>;
        if outside {
            thetas = evenly(count);
        } else if ring == 1 {
            g.sort_by_name(&mut members);
            members = ring_order(members, g);
            let sizes: Vec<Size> = members.iter().map(|m| spokes.get(m).copied().unwrap_or_default()).collect();
            let shares: Vec<usize> = members.iter().map(|m| below[*m]).collect();
            let gaps;
            (thetas, gaps) = spread_spokes(0.0, &sizes, &shares);
            for (k, node) in members.iter().enumerate() {
                let before = gaps[(k + count - 1) % count];
                let (mut low, mut high) = (thetas[k] - before / 2.0, thetas[k] + gaps[k] / 2.0);
                if high - low > WEDGE_MAX {
                    (low, high) = (thetas[k] - WEDGE_MAX / 2.0, thetas[k] + WEDGE_MAX / 2.0);
                }
                wedge[*node] = Some((low, high));
            }
            alone = Some(members[0]).filter(|_| count == 1);
        } else if !wedges {
            members.sort_by(|a, b| angle[parent[*a]].total_cmp(&angle[parent[*b]]).then(g.rank[*a].cmp(&g.rank[*b])));
            thetas = match alone.filter(|_| ring == 2) {
                Some(only) => (0..count)
                    .map(|k| angle[only] - WEDGE_MAX / 2.0 + WEDGE_MAX * (k as f64 + 0.5) / count as f64)
                    .collect(),
                None => evenly(count),
            };
        } else {
            members.sort_by(|a, b| {
                let (pa, pb) = (start_of(&wedge, parent[*a]), start_of(&wedge, parent[*b]));
                pa.total_cmp(&pb).then(g.rank[*a].cmp(&g.rank[*b]))
            });
            let mut owners: Vec<usize> = Vec::new();
            for node in &members {
                if !owners.contains(&parent[*node]) {
                    owners.push(parent[*node]);
                }
            }
            members.clear();
            for owner in owners {
                let (low, high) = wedge[owner].unwrap_or_default();
                let mut kids = children[owner].clone();
                g.sort_by_name(&mut kids);
                let total = kids.iter().map(|kid| below[*kid]).sum::<usize>() as f64;
                let mut start = low;
                for kid in kids {
                    let end = start + (high - low) * below[kid] as f64 / total;
                    wedge[kid] = Some((start, end));
                    members.push(kid);
                    start = end;
                }
            }
            let middle = |node: &usize| wedge[*node].map_or(0.0, |(low, high)| (low + high) / 2.0);
            thetas = members.iter().map(middle).collect();
        }
        let mut distance = step * ring as f64;
        let mut stagger = 0.0;
        if spacing > 0.0 {
            let mut even = count as f64 * spacing / TURN;
            let widths: Option<Vec<f64>> = members.iter().map(|node| wedge[*node].map(|(low, high)| high - low)).collect();
            if let Some(widths) = widths.filter(|_| ring > 1) {
                let crowded = high(widths.iter().map(|w| spacing / w.max(1e-9)));
                even = even.max(crowded.min(4.0 * even));
            }
            distance = distance.max(previous + step).max(even);
            let linked = || members.iter().any(|node| g.near[*node].iter().any(|other| members.contains(other)));
            if ring == 1 && linked() {
                stagger = RING_STAGGER;
            }
        }
        previous = distance * (1.0 + 2.0 * stagger);
        for (k, node) in members.iter().enumerate() {
            let theta: f64 = thetas[k];
            angle[*node] = theta;
            let reach = distance * (1.0 + stagger * (k % 3) as f64);
            at[*node] = [cx + reach * theta.cos(), cy + reach * theta.sin()];
        }
    }
    at
}

// ─── The tree out from a main character ─────────────────────────────────────

/// Every name of `ids` round the one it hangs from, `root` at (0, 0); the names that do not reach it go
/// under the picture, each group the same way round its busiest name. In the order to place them.
pub fn tree_layout(g: &Picture, ids: &[usize], root: usize) -> Vec<(usize, Point)> {
    let clear = LINE_CLEARANCE + ROOM_GAP;
    let mut between: HashMap<(usize, usize), Size> = HashMap::new();
    for ((a, b), size) in g.edges.iter().zip(&g.labels) {
        if let Some(size) = size {
            between.insert((*a, *b), *size);
            between.insert((*b, *a), *size);
        }
    }
    let n = g.len();
    let mut depth: Vec<Option<usize>> = vec![None; n];
    depth[root] = Some(0);
    let mut queue = vec![root];
    let mut next = 0;
    while next < queue.len() {
        let node = queue[next];
        next += 1;
        for other in &g.near[node] {
            if depth[*other].is_none() {
                depth[*other] = depth[node].map(|d| d + 1);
                queue.push(*other);
            }
        }
    }
    let mut parent: Vec<Option<usize>> = vec![None; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for node in &queue[1..] {
        let ups = g.near[*node].iter().filter(|other| depth[**other].map(|d| d + 1) == depth[*node]);
        let Some(up) = ups.max_by_key(|other| (g.near[**other].len(), g.rank[**other])) else { continue };
        parent[*node] = Some(*up);
        children[*up].push(*node);
    }
    let mut below = vec![1_usize; n];
    for node in queue.iter().rev() {
        below[*node] = 1 + children[*node].iter().map(|kid| below[*kid]).sum::<usize>();
    }

    // bottom up: where each child sits relative to its parent, and how far each subtree reaches
    let mut reaches = vec![0.0; n];
    let mut offset = vec![(0.0, 0.0); n];
    for node in queue.iter().rev().copied() {
        let own = hypot(g.sizes[node].0, g.sizes[node].1) / 2.0 + clear;
        if children[node].is_empty() {
            reaches[node] = own;
            continue;
        }
        let mut kids = std::mem::take(&mut children[node]);
        g.sort_by_name(&mut kids);
        let kids = ring_order(kids, g);
        let count = kids.len();
        let full = node == root;
        let span = if full { TURN } else { (TURN * FAN_SHARE).min((PI / 2.0).max(0.5 * PI * count as f64)) };
        let sizes: Vec<Size> = kids.iter().map(|kid| between.get(&(node, *kid)).copied().unwrap_or_default()).collect();
        let angles: Vec<f64> = if full {
            spread_spokes(0.0, &sizes, &kids.iter().map(|kid| below[*kid]).collect::<Vec<_>>()).0
        } else {
            // a fan whose middle points at angle 0 (turned away from the parent later)
            let weight = |(kid, (lw, lh)): (&usize, &Size)| {
                (lh / 2.0 + clear).max(lw / 4.0 + clear) + reaches[*kid] / 2.0
            };
            let weights: Vec<f64> = kids.iter().zip(&sizes).map(weight).collect();
            let total = sum(weights.iter().copied());
            let mut run = 0.0;
            let place = |value: &f64| {
                let share = value / total * span;
                let angle = run + share / 2.0 - span / 2.0;
                run += share;
                angle
            };
            weights.iter().map(place).collect()
        };
        let gap_of = |k: usize| {
            if count == 1 {
                return if full { PI } else { span / 2.0 };
            }
            // the end children of a fan: the gap to the parent's line beyond the fan's edge
            let outside = PI * (1.0 - FAN_SHARE);
            let wrap = angles[0] + TURN - angles[count - 1];
            let before = match k {
                0 if full => wrap,
                0 => angles[0] + span / 2.0 + outside,
                _ => angles[k] - angles[k - 1],
            };
            let after = match k + 1 < count {
                true => angles[k + 1] - angles[k],
                false if full => wrap,
                false => span / 2.0 - angles[k] + outside,
            };
            before.min(after)
        };
        let linked = |kid: usize| g.near[kid].iter().any(|other| kids.contains(other));
        let mut distances: Vec<f64> = Vec::new();
        for (k, kid) in kids.iter().copied().enumerate() {
            let (theta, (lw, lh)): (f64, Size) = (angles[k], sizes[k]);
            let (along, sideways) = if full {
                (reach(theta.cos(), theta.sin(), sizes[k]), reach(theta.sin(), theta.cos(), sizes[k]) + clear)
            } else {
                // a fan is turned later: the label's own angle is not known yet, so a middling case
                (lw.max(lh) / 2.0, lw.max(lh) / 2.0 * 0.7 + clear)
            };
            let sine = gap_of(k).min(PI / 2.0).sin().max(0.05);
            let pill = (along + sideways / sine).max(own + along + clear);
            let mut distance = pill + along + clear + hypot(g.sizes[kid].0, g.sizes[kid].1) / 2.0;
            if count > 1 && reaches[kid] > own {
                let wide = (reaches[kid] + clear) / sine;
                distance = distance.max(wide.min(distance + reaches[kid]));
            }
            distances.push(distance);
        }
        let plain = (0..count).filter(|k| !linked(kids[*k]) && children[kids[*k]].is_empty()).map(|k| distances[k]);
        let plain = high(plain);
        if plain.is_finite() {
            for k in (0..count).filter(|k| linked(kids[*k])) {
                distances[k] = distances[k].max(plain * TREE_OUTER);
            }
        }
        for (k, kid) in kids.iter().enumerate() {
            offset[*kid] = (angles[k], distances[k]);
        }
        reaches[node] = own.max(high(kids.iter().zip(&distances).map(|(kid, d)| d + reaches[*kid])));
        children[node] = kids;
    }
    // top down: positions, each fan turned to point away from the parent
    let mut at = vec![[0.0, 0.0]; n];
    let mut heading = vec![0.0; n];
    for node in &queue[1..] {
        let Some(up) = parent[*node] else { continue };
        let (theta, distance) = offset[*node];
        let angle: f64 = theta + if parent[up].is_some() { heading[up] } else { 0.0 };
        heading[*node] = angle;
        at[*node] = [at[up][0] + distance * angle.cos(), at[up][1] + distance * angle.sin()];
    }
    // out from the root, the names with most relations first, else in their order round their parents
    let mut order = vec![root];
    let mut next = 0;
    while next < order.len() {
        order.extend_from_slice(&children[order[next]]);
        next += 1;
    }
    order.sort_by_key(|node| (depth[*node], std::cmp::Reverse(g.near[*node].len())));
    let mut placed: Vec<(usize, Point)> = order.iter().map(|node| (*node, at[*node])).collect();
    let rest: Vec<usize> = ids.iter().copied().filter(|node| depth[*node].is_none()).collect();
    if let Some(first) = rest.iter().copied().max_by_key(|node| (g.near[*node].len(), g.rank[*node])) {
        let group = tree_layout(g, &rest, first);
        let (x0, y0) = (low(group.iter().map(|(_, p)| p[0])), low(group.iter().map(|(_, p)| p[1])));
        let under = |[x, y]: Point| [x - x0 - reaches[root], y - y0 + reaches[root] + 4.0 * clear];
        placed.extend(group.into_iter().map(|(node, p)| (node, under(p))));
    }
    placed
}

/// Round a name with several relations that have no other relation, those spread over the free directions
/// between its other lines, far enough out that each label clears the lines beside it.
pub fn fan_out(at: &mut [Point], g: &Picture) {
    let leaf = |node: usize| g.lines[node].len() == 1;
    let mut done = vec![false; g.len()];
    let mut hubs: Vec<usize> = (0..g.len()).filter(|i| !g.lines[*i].is_empty()).collect();
    hubs.sort_by_key(|i| (std::cmp::Reverse(g.lines[*i].len()), g.rank[*i]));
    for hub in hubs {
        let links = &g.lines[hub];
        let mut leaves: Vec<(usize, usize)> = links.iter().copied().filter(|(_, o)| leaf(*o) && !done[*o]).collect();
        if leaves.len() < FAN_MIN || done[hub] || 2 * leaves.len() < links.len() {
            continue; // mostly lines to names with other relations: the gaps between those decide
        }
        let [hx, hy] = at[hub];
        let angles: Vec<f64> = at.iter().map(|p| mod_turn((p[1] - hy).atan2(p[0] - hx))).collect();
        let sorted = |mut values: Vec<f64>| {
            values.sort_by(f64::total_cmp);
            values
        };
        let fixed = sorted(links.iter().filter(|(_, o)| !leaf(*o)).map(|(_, o)| angles[*o]).collect());
        let every = sorted(links.iter().map(|(_, o)| angles[*o]).collect());
        leaves.sort_by(|a, b| angles[a.1].total_cmp(&angles[b.1]).then(g.rank[a.1].cmp(&g.rank[b.1])));
        let label = |index: usize| g.labels[index].unwrap_or_default();
        let sideways = |theta: f64, index: usize| reach(theta.sin(), theta.cos(), label(index)) + LINE_CLEARANCE;
        // the label in the middle of the line already clears the lines on both sides
        let roomy = |(index, other): &(usize, usize)| {
            let theta = angles[*other];
            let i = every.iter().position(|v| *v == theta).unwrap_or(0);
            let before = or(mod_turn(theta - every[(i + every.len() - 1) % every.len()]), TURN);
            let after = or(mod_turn(every[(i + 1) % every.len()] - theta), TURN);
            distance(at[*other], at[hub]) / 2.0 * before.min(after).min(PI / 2.0).sin() >= sideways(theta, *index)
        };
        if leaves.iter().all(roomy) {
            done[hub] = true;
            continue;
        }
        let lengths = sorted(links.iter().map(|(_, o)| distance(at[*o], at[hub])).collect());
        let mut longest = 2.5 * lengths[lengths.len() / 2];
        let count = leaves.len();
        let mut slots = vec![(0.0, 0.0); count];
        if fixed.is_empty() {
            let sizes: Vec<Size> = leaves.iter().map(|(index, _)| label(*index)).collect();
            let (thetas, gaps) = spread_spokes(angles[leaves[0].1], &sizes, &vec![1; count]);
            for k in 0..count {
                slots[k] = (thetas[k], gaps[(k + count - 1) % count].min(gaps[k]));
            }
            longest = BIG;
        } else {
            // each leaf stays in the gap between two other lines it is in now, spread evenly there
            let gap_of = |other: usize| fixed.iter().filter(|v| **v <= angles[other]).count() % fixed.len();
            for gap in 0..fixed.len() {
                let members: Vec<usize> = (0..count).filter(|k| gap_of(leaves[*k].1) == gap).collect();
                let low = fixed[(gap + fixed.len() - 1) % fixed.len()];
                let high = if gap > 0 { fixed[gap] } else { fixed[0] + TURN };
                let width = or(mod_turn(high - low), TURN);
                let parts = (members.len() + 1) as f64;
                for (k, order) in members.into_iter().enumerate() {
                    slots[order] = (low + width * (k + 1) as f64 / parts, width / parts);
                }
            }
        }
        for ((index, other), (theta, spacing)) in leaves.into_iter().zip(slots) {
            let size = g.sizes[other];
            let sine = spacing.min(PI / 2.0).sin().max(0.05);
            let need = 2.0 * sideways(theta, index) / sine + size.0.max(size.1) / 2.0;
            let far = distance(at[other], [hx, hy]).max(need.min(longest));
            at[other] = [hx + far * theta.cos(), hy + far * theta.sin()];
            done[other] = true;
        }
        done[hub] = true;
    }
}
