//! Where the names of the Relations & Gender Tracker stand: `relations_tracking.layout_graph`, digit for
//! digit, so a book has the same picture in every Glossarion. The desktop UI measures the text and draws.
//!
//! Names are placed one at a time near where a force layout, rings round the focus or a tree out from the
//! main character put them (`placing`), then the room pass checks that no box or label covers another and
//! no line comes near a label or a name it does not end at (`room`).

mod geometry;
mod placing;
mod room;
mod start;

pub use geometry::{Point, Size};

use geometry::*;
use placing::{place_one_by_one, FocusRing, Guide, Placed};
use room::{has_problems, make_room, room_cell, Spots};
use start::{fan_out, plain_layout, tree_layout, Rings};
use std::collections::{HashMap, HashSet};

/// Above this many lines room is made for the focus character's labels only.
pub const ROOM_FOR_LABELS_MAX_EDGES: usize = 120;
/// Above it, up to this many lines all stay clear of the names they do not end at, else the focus's do.
const NAME_LINES_MAX_EDGES: usize = 160;
/// Up to this many names the room pass alone is tried too, and kept unless placing one by one ends smaller
/// than this share of it.
const COMPARE_MAX_NAMES: usize = 40;
const COMPARE_GAIN: f64 = 0.85;
/// A guide is given up once what it has placed reaches this many times past the best so far.
const GIVE_UP: f64 = 1.35;
const GIVE_UP_FOCUS: f64 = 1.0;
/// How far apart the candidate spots on a ray are; the second is tried while placing took few checks.
const GROW_RAYS: [f64; 2] = [1.1, 1.05];
const TRY_TOO_CHECKS: usize = 4500;
/// In the guide from the picture without a focus, the focus moves this share of the way to the middle.
const KEPT_PULL: f64 = 0.5;
/// How far apart the spots tried for a focus without relations are.
const LONER_STEP: f64 = 18.0;

/// The names and lines of one picture: the box of every name, the label of every line that has one.
struct Picture {
    sizes: Vec<Size>,
    /// Two different names each.
    edges: Vec<(usize, usize)>,
    labels: Vec<Option<Size>>,
    /// Every name's place in the order of the ids (ties are settled by it).
    rank: Vec<usize>,
    /// Every name's lines (which, the name at the other end), and those names.
    lines: Vec<Vec<(usize, usize)>>,
    near: Vec<Vec<usize>>,
}

impl Picture {
    fn new(sizes: Vec<Size>, edges: Vec<(usize, usize)>, labels: Vec<Option<Size>>, rank: Vec<usize>) -> Self {
        let mut lines = vec![Vec::new(); sizes.len()];
        for (index, (a, b)) in edges.iter().enumerate() {
            lines[*a].push((index, *b));
            lines[*b].push((index, *a));
        }
        let near = lines.iter().map(|own: &Vec<(usize, usize)>| own.iter().map(|(_, other)| *other).collect()).collect();
        Self { sizes, edges, labels, rank, lines, near }
    }

    fn len(&self) -> usize {
        self.sizes.len()
    }

    fn sort_by_name(&self, names: &mut [usize]) {
        names.sort_by_key(|name| self.rank[*name]);
    }

    /// The names of `keep` alone (and the lines between them).
    fn part(&self, keep: &[usize]) -> Self {
        let index: HashMap<usize, usize> = keep.iter().enumerate().map(|(new, old)| (*old, new)).collect();
        let kept: Vec<usize> =
            (0..self.edges.len()).filter(|i| index.contains_key(&self.edges[*i].0) && index.contains_key(&self.edges[*i].1)).collect();
        Self::new(
            keep.iter().map(|i| self.sizes[*i]).collect(),
            kept.iter().map(|i| (index[&self.edges[*i].0], index[&self.edges[*i].1])).collect(),
            kept.iter().map(|i| self.labels[*i]).collect(),
            keep.iter().map(|i| self.rank[*i]).collect(),
        )
    }

    fn touches(&self, index: usize, name: Option<usize>) -> bool {
        name.is_some_and(|name| self.edges[index].0 == name || self.edges[index].1 == name)
    }
}

/// The names' places and where along each line (from its first name) its label has room.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Arrangement {
    pub positions: Vec<Point>,
    pub spots: Vec<Option<f64>>,
    /// Too many lines to make room for every label: the focus character's only.
    pub labels_capped: bool,
}

/// Arranges `names` (id, box) and the `lines` between them (two names, label size); `focus`: the name the
/// picture is built round. A line from a name to itself takes no part, nor a second one between the same
/// two names (a book's graph has neither): no room could ever be made for the labels of both.
pub fn arrange(names: &[(String, Size)], lines: &[(usize, usize, Option<Size>)], focus: Option<usize>) -> Arrangement {
    let mut order: Vec<usize> = (0..names.len()).collect();
    order.sort_by_key(|i| &names[*i].0);
    let mut rank = vec![0; names.len()];
    order.iter().enumerate().for_each(|(place, i)| rank[*i] = place);
    let mut pairs = HashSet::new();
    let mut first = |(a, b): (usize, usize)| a != b && pairs.insert((a.min(b), a.max(b)));
    let drawn: Vec<usize> = (0..lines.len()).filter(|i| first((lines[*i].0, lines[*i].1))).collect();
    let g = Picture::new(
        names.iter().map(|(_, size)| *size).collect(),
        drawn.iter().map(|i| (lines[*i].0, lines[*i].1)).collect(),
        drawn.iter().map(|i| lines[*i].2).collect(),
        rank,
    );
    let width = (230.0 * (names.len().max(1) as f64).sqrt() * 1.6).max(900.0);
    let found = layout(g, width, width * 0.68, focus);
    let mut spots = vec![None; lines.len()];
    drawn.iter().zip(found.spots).for_each(|(i, t)| spots[*i] = t);
    Arrangement { spots, ..found }
}

fn layout(mut g: Picture, width: f64, height: f64, centre: Option<usize>) -> Arrangement {
    let edges = g.edges.len();
    if g.len() == 0 {
        return Arrangement::default();
    }
    if let Some(centre) = centre.filter(|c| edges > 0 && g.lines[*c].is_empty()) {
        return round_a_loner(g, width, height, centre);
    }
    let labels_capped = edges > ROOM_FOR_LABELS_MAX_EDGES;
    let mut name_lines = vec![true; edges];
    if labels_capped {
        // too many to make room for all: the focus character's only
        let mine: Vec<bool> = (0..edges).map(|i| g.touches(i, centre)).collect();
        let few = mine.iter().zip(&g.labels).filter(|(mine, size)| **mine && size.is_some()).count() <= ROOM_FOR_LABELS_MAX_EDGES;
        for (label, mine) in g.labels.iter_mut().zip(&mine) {
            *label = label.filter(|_| *mine && few);
        }
        if edges > NAME_LINES_MAX_EDGES {
            name_lines = mine;
        }
    }
    // how far apart names on a ring round a focus start: about a name box, or a label
    let labels: Vec<Size> = g.labels.iter().flatten().copied().collect();
    let mut spacing = 0.8 * sum(g.sizes.iter().map(|(w, _)| *w)) / g.len() as f64;
    if !labels.is_empty() {
        spacing = spacing.max(0.6 * sum(labels.iter().map(|(w, h)| w + h)) / labels.len() as f64);
    }
    let mut spokes = HashMap::new();
    for index in (0..edges).filter(|i| g.touches(*i, centre)) {
        let (a, b) = g.edges[index];
        if let Some(size) = g.labels[index] {
            spokes.insert(if Some(a) == centre { b } else { a }, size);
        }
    }
    let wedges = !labels_capped;
    let rings = centre.map(|focus| Rings { focus, spacing, spokes: &spokes, wedges });
    let mut positions = plain_layout(&g, width, height, rings, spacing);
    let mut spots = vec![None; edges];
    if g.len() == 1 {
        return Arrangement { positions, spots, labels_capped: false };
    }
    // names without a line take no part in making room: they go in rows under the picture
    let related: Vec<usize> = (0..g.len()).filter(|i| edges == 0 || !g.lines[*i].is_empty()).collect();
    let part = g.part(&related);
    let pick = |points: &[Point]| related.iter().map(|i| points[*i]).collect::<Vec<_>>();
    let pinned = centre.and_then(|c| related.iter().position(|i| *i == c));
    let work = Work { g: &part, name_lines: &name_lines, pinned, aspect: width / height };
    // the picture without a focus, for `kept_guide`
    let plain = || pick(&plain_layout(&g, width, height, None, spacing));
    let (moved, room) = work.make(pick(&positions), plain);
    for (i, p) in related.iter().zip(&moved) {
        positions[*i] = *p;
    }
    spots.clone_from(&room);
    if related.len() < g.len() {
        rows_under(&mut positions, &related, &g);
    }
    Arrangement { positions, spots, labels_capped }
}

/// The names with relations and what the picture made of them must keep to.
struct Work<'a> {
    g: &'a Picture,
    name_lines: &'a [bool],
    /// The focus.
    pinned: Option<usize>,
    /// The window is this many times as wide as high.
    aspect: f64,
}

impl Work<'_> {
    /// Every name placed, from where `start` has them, and the labels' spots.
    fn make(&self, mut start: Vec<Point>, plain: impl Fn() -> Vec<Point>) -> (Vec<Point>, Spots) {
        let (g, pinned) = (self.g, self.pinned);
        let first = start.clone();
        if pinned.is_none() {
            fan_out(&mut start, g);
        }
        let focus = pinned.map(|name| (name, start[name]));
        let none: Spots = vec![None; g.edges.len()];
        let room = |at: Vec<Point>, spots: Spots| make_room(g, at, self.name_lines, pinned, spots);
        // one by one unless the start already leaves room for everything, or every line runs from one name
        // (a plain star: the rings and the room pass make it smaller)
        let hub_of_all = |name: usize| g.lines[name].len() == g.edges.len();
        let star = g.edges.len() > 2
            && match pinned {
                Some(pinned) => hub_of_all(pinned),
                None => (0..g.len()).any(hub_of_all),
            };
        let capped = g.edges.len() > ROOM_FOR_LABELS_MAX_EDGES;
        let one_by_one = (!capped || pinned.is_some()) && !star && has_problems(g, &start, self.name_lines);
        let (mut moved, mut spots) = if !one_by_one {
            room(start, none.clone())
        } else {
            let best = self.place(&start, &first, plain);
            // a few names: the room pass alone is cheap here, and keeps the picture nearest the guide
            let other = (g.len() <= COMPARE_MAX_NAMES).then(|| room(start, none.clone()));
            match other {
                Some(other)
                    if self.ring_holds(&other.0) >= self.ring_holds(&best.0)
                        && self.drawn_extent(&best) > COMPARE_GAIN * self.drawn_extent(&other) =>
                {
                    other
                }
                _ => best,
            }
        };
        if let Some((name, [x, y])) = focus {
            // the focus where the rings have it, whichever guide won
            let (dx, dy) = (x - moved[name][0], y - moved[name][1]);
            moved.iter_mut().for_each(|p| *p = [p[0] + dx, p[1] + dy]);
        }
        if spots.iter().any(Option::is_some) {
            let mut placed = Placed::new(g, room_cell(g), self.name_lines);
            let mut order: Vec<usize> = (0..g.len()).collect();
            g.sort_by_name(&mut order);
            for node in order {
                placed.place(node, moved[node], &[]);
            }
            for (index, t) in spots.iter().enumerate() {
                if let Some(t) = t {
                    placed.add_label_at(index, *t);
                }
            }
            placed.slide_labels();
            spots = placed.spots;
        }
        (moved, spots)
    }

    /// Guided by the start and, round a main character, by a tree out from it; round a focus also by the
    /// picture without one: the smallest picture is kept. `first`: the start before names were fanned out.
    fn place(&self, start: &[Point], first: &[Point], plain: impl Fn() -> Vec<Point>) -> (Vec<Point>, Spots) {
        let (g, pinned) = (self.g, self.pinned);
        let cell = room_cell(g);
        let mut attempts: Vec<(Vec<Point>, Option<usize>, Option<Vec<usize>>)> =
            vec![(start.to_vec(), pinned, pinned.map(|centre| out_from(g, centre)))];
        let mut names: Vec<usize> = (0..g.len()).collect();
        g.sort_by_name(&mut names);
        if let Some(hub) = tree_root(g, pinned) {
            let tree = tree_layout(g, &names, hub);
            let mut guide = start.to_vec();
            for (node, [x, y]) in &tree {
                guide[*node] = [first[hub][0] + x, first[hub][1] + y];
            }
            attempts.push((guide, Some(hub), Some(tree.iter().map(|(node, _)| *node).collect())));
        }
        if let Some(centre) = pinned {
            let (guide, order) = kept_guide(g, &names, centre, plain);
            attempts.push((guide, pinned, Some(order)));
        }
        let mut best: Option<((bool, f64), (Vec<Point>, Spots))> = None;
        let mut work = 0;
        for grow_ray in GROW_RAYS {
            if best.is_some() && (work > TRY_TOO_CHECKS || pinned.is_some()) {
                break;
            }
            for (at, root, order) in &attempts {
                let guide = Guide { at, root: *root, order: order.as_deref(), centred: pinned.is_some() && *root == pinned };
                let give_up = best.as_ref().filter(|b| !b.0 .0).map(|b| b.0 .1);
                let give_up = give_up.map(|size| if pinned.is_none() { GIVE_UP * size } else { GIVE_UP_FOCUS * size });
                let Some(done) = place_one_by_one(g, &guide, self.name_lines, cell, self.aspect, give_up, grow_ray) else {
                    continue;
                };
                work += done.checks;
                let made = make_room(g, done.at, self.name_lines, pinned, done.spots);
                // round a focus: a picture whose first ring holds only the focus's relations first
                let size = (!self.ring_holds(&made.0), self.drawn_extent(&made));
                if best.as_ref().is_none_or(|b| size < b.0) {
                    best = Some((size, made));
                }
            }
        }
        best.map_or_else(|| (start.to_vec(), vec![None; g.edges.len()]), |b| b.1)
    }

    /// No name but the focus's own relations lies inside their ring round it.
    fn ring_holds(&self, at: &[Point]) -> bool {
        let Some(centre) = self.pinned else { return true };
        let own = &self.g.near[centre];
        let ring = FocusRing::new(at[centre], own.iter().collect::<HashSet<_>>().into_iter().map(|i| at[*i]));
        ring.is_none_or(|ring| !(0..at.len()).any(|i| i != centre && !own.contains(&i) && ring.holds(at[i])))
    }

    /// How far the names and labels must be zoomed out to fit the window (centred on the focus).
    fn drawn_extent(&self, (at, spots): &(Vec<Point>, Spots)) -> f64 {
        let g = self.g;
        let mut boxes: Vec<Rect> = at.iter().zip(&g.sizes).map(|(p, size)| rect(*p, *size, 0.0)).collect();
        for (index, (a, b)) in g.edges.iter().enumerate() {
            if let (Some(t), Some(size)) = (spots[index], g.labels[index]) {
                boxes.push(rect(along(at[*a], at[*b], t), size, 0.0));
            }
        }
        let (width, height) = centred_size(&boxes, self.pinned.map(|centre| at[centre]));
        width.max(self.aspect * height)
    }
}

/// The main character everything hangs from: one name with at least twice the relations of any other,
/// related to at least a third of all names with relations; the focus instead when there is one.
fn tree_root(g: &Picture, pinned: Option<usize>) -> Option<usize> {
    if pinned.is_some_and(|name| (0..g.edges.len()).all(|i| g.touches(i, Some(name)))) {
        return None;
    }
    let mut ranked: Vec<usize> = (0..g.len()).filter(|i| !g.lines[*i].is_empty()).collect();
    if ranked.len() < 3 {
        return None;
    }
    ranked.sort_by_key(|i| (std::cmp::Reverse(g.lines[*i].len()), g.rank[*i]));
    let (top, second) = (g.lines[ranked[0]].len(), g.lines[ranked[1]].len());
    (top >= 2 * second && 3 * top >= ranked.len() && top < g.edges.len()).then_some(pinned.unwrap_or(ranked[0]))
}

/// The names out from `centre` by their steps from it, those with most relations first at each step.
fn out_from(g: &Picture, centre: usize) -> Vec<usize> {
    let mut depth = vec![usize::MAX; g.len()];
    depth[centre] = 0;
    let mut queue = vec![centre];
    let mut next = 0;
    while next < queue.len() {
        let node = queue[next];
        next += 1;
        for other in &g.near[node] {
            if depth[*other] == usize::MAX {
                depth[*other] = depth[node] + 1;
                queue.push(*other);
            }
        }
    }
    let mut names: Vec<usize> = (0..g.len()).collect();
    names.sort_by_key(|i| (depth[*i], std::cmp::Reverse(g.near[*i].len()), g.rank[*i]));
    names
}

/// Where the picture without a focus has the names, `centre` moved part of the way to its middle and its
/// relations drawn in close round it; and the order to place them in: the focus, its relations, the rest.
fn kept_guide(g: &Picture, names: &[usize], centre: usize, plain: impl Fn() -> Vec<Point>) -> (Vec<Point>, Vec<usize>) {
    let mut order = g.near[centre].clone();
    order.sort_by_key(|i| (std::cmp::Reverse(g.near[*i].len()), g.rank[*i]));
    order.dedup();
    order.insert(0, centre);
    let mut guide;
    if let Some(hub) = tree_root(g, None) {
        guide = vec![[0.0, 0.0]; g.len()];
        for (node, p) in tree_layout(g, names, hub) {
            guide[node] = p;
            if !order.contains(&node) {
                order.push(node);
            }
        }
    } else {
        guide = plain();
        fan_out(&mut guide, g);
    }
    let (x0, x1, y0, y1) = limits(&guide);
    let [gx, gy] = guide[centre];
    let (px, py) = (gx + ((x0 + x1) / 2.0 - gx) * KEPT_PULL, gy + ((y0 + y1) / 2.0 - gy) * KEPT_PULL);
    guide[centre] = [px, py];
    let (fw, fh) = g.sizes[centre];
    let clear = 2.0 * LINE_CLEARANCE + ROOM_GAP;
    for (index, other) in &g.lines[centre] {
        let [ox, oy] = guide[*other];
        let (mut dx, mut dy) = (ox - gx, oy - gy);
        let mut length = hypot(dx, dy);
        if length < 1e-6 {
            (dx, dy, length) = (1.0, 0.0, 1.0);
        }
        let (ux, uy) = (dx / length, dy / length);
        let ((ow, oh), (lw, lh)) = (g.sizes[*other], g.labels[*index].unwrap_or_default());
        let short = ux.abs() * (fw + ow) / 2.0
            + uy.abs() * (fh + oh) / 2.0
            + 2.0 * (ux.abs() * lw + uy.abs() * lh)
            + 2.0 * clear;
        let reach = hypot(ox - px, oy - py).min(short);
        guide[*other] = [px + ux * reach, py + uy * reach];
    }
    (guide, order)
}

/// A focus without relations: the picture without it, and it at the free spot nearest the middle.
fn round_a_loner(g: Picture, width: f64, height: f64, centre: usize) -> Arrangement {
    let rest: Vec<usize> = (0..g.len()).filter(|i| *i != centre).collect();
    let base = layout(g.part(&rest), width, height, None);
    let mut positions = vec![[0.0, 0.0]; g.len()];
    for (i, p) in rest.iter().zip(&base.positions) {
        positions[*i] = *p;
    }
    let labels = g.labels.iter().zip(&base.spots).map(|(size, t)| size.filter(|_| t.is_some())).collect();
    let g = Picture::new(g.sizes, g.edges, labels, g.rank);
    let all = vec![true; g.edges.len()];
    let mut placed = Placed::new(&g, room_cell(&g), &all);
    let mut order = rest.clone();
    g.sort_by_name(&mut order);
    for node in order {
        placed.place(node, positions[node], &[]);
    }
    for (index, t) in base.spots.iter().enumerate() {
        if let Some(t) = t {
            placed.add_label_at(index, *t);
        }
    }
    let related: Vec<Point> = rest.iter().filter(|i| !g.lines[**i].is_empty()).map(|i| positions[*i]).collect();
    let (x0, x1, y0, y1) = limits(&related);
    let (mx, my) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let (w, h) = span(&base.positions);
    let mut spot = None;
    let mut radius = 0.0;
    while spot.is_none() && radius <= w.max(h).max(1.0) {
        let count = if radius == 0.0 { 1 } else { ((TURN * radius / LONER_STEP) as usize).max(8) };
        let way = |k: usize| {
            let theta = TURN * k as f64 / count as f64;
            [radius * theta.cos(), radius * theta.sin()]
        };
        let mut tries: Vec<Point> = (0..count).map(way).collect();
        let key = |d: &Point| [d[1].abs(), d[0], d[1]];
        tries.sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap_or(std::cmp::Ordering::Equal));
        spot = tries.into_iter().map(|d| [mx + d[0], my + d[1]]).find(|p| {
            let (bad, moved) = placed.check(centre, *p, false, 1);
            bad == 0 && moved.is_empty()
        });
        radius += LONER_STEP;
    }
    positions[centre] = spot.unwrap_or_else(|| {
        let bottom = high(rest.iter().map(|i| placed.name_box[*i][3]));
        [mx, bottom + g.sizes[centre].1 + ROOM_GAP + 2.0 * LINE_CLEARANCE]
    });
    Arrangement { positions, ..base }
}

/// The names without relations in rows under the others, as wide as the picture.
fn rows_under(positions: &mut [Point], related: &[usize], g: &Picture) {
    let gap = ROOM_GAP + 2.0 * LINE_CLEARANCE;
    let boxes: Vec<Rect> = related.iter().map(|i| rect(positions[*i], g.sizes[*i], 0.0)).collect();
    let loose: Vec<usize> = (0..g.len()).filter(|i| !related.contains(i)).collect();
    let left = low(boxes.iter().map(|b| b[0]));
    let right = high(boxes.iter().map(|b| b[2])).max(left + high(loose.iter().map(|i| g.sizes[*i].0)));
    let row = high(loose.iter().map(|i| g.sizes[*i].1)) + gap;
    let (mut x, mut y) = (left, high(boxes.iter().map(|b| b[3])) + gap + row / 2.0);
    for i in loose {
        let w = g.sizes[i].0;
        if x > left && x + w > right {
            (x, y) = (left, y + row);
        }
        positions[i] = [x + w / 2.0, y];
        x += w + gap;
    }
}
