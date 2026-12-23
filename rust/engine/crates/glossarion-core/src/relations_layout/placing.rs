//! Names placed one at a time near where a guide puts them (`_place_one_by_one`), each at the nearest spot
//! where it, its lines to the names already placed and their labels clear everything placed.

use super::geometry::*;
use super::room::{near_rect, Spots};
use super::Picture;
use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

/// Candidate spots round the guide's: rings this far apart, first evenly, then each this many times as
/// far, out to `REACH` times the guide's size.
const STEP: f64 = 36.0;
const GROW: f64 = 1.12;
const REACH: f64 = 1.5;
/// A name with placed relations is also tried out from the busiest of them, turned this far from where the
/// guide expects it (and half a turn).
const TURN_STEP: f64 = 0.06;
const TURN_STEPS: i32 = 10;
const WIDE_TURNS: [f64; 5] = [0.8, 1.05, 1.4, 1.9, 2.4];
/// ... and at the nearest of the spots round the middle of them.
const MIDDLE: usize = 200;
/// How much the length of a name's lines counts against a spot, next to its distance from the guide spot.
const SHORTER: f64 = 1.05;
/// Spots tried again without keeping the planned lines clear, when none kept them clear.
const UNPLANNED: usize = 400;
/// Spots counted in full for a name no spot suits (the least bad wins; the room pass fixes the rest).
const FALLBACK: usize = 40;
/// Labels already placed that may slide along their lines to make room for one name.
const SLIDES: usize = 8;
/// Spots first tried at least this far apart, then the better ones near the one found.
const COARSE: f64 = 90.0;
/// A name with no room: what is placed spreads out this many times over, at most this often.
const SPREAD: f64 = 1.2;
const REGROW: usize = 6;
/// Names at the edge of the picture tried nearer their relations, when they reach this far past the rest.
const PULL_TRIES: usize = 40;
const PULL_GAIN: f64 = 40.0;
const PULL_SPOTS: usize = 60;

type PlacedLabel = (usize, Rect, f64);

/// A line planned from a placed name to where a related name not yet placed is expected.
struct Ghost {
    line: Line,
    from: usize,
    to: usize,
}

/// What is filed near some cells.
struct Near {
    names: Vec<usize>,
    labels: Vec<usize>,
    lines: Vec<usize>,
    ghosts: Vec<usize>,
}

/// What a label's spot must also stay clear of.
struct Beside<'b> {
    /// The label's own line, when it is placed already.
    skip_line: Option<usize>,
    lines: &'b [Line],
    boxes: &'b [Rect],
    skip_labels: &'b [usize],
}

const NOTHING: Beside = Beside { skip_line: None, lines: &[], boxes: &[], skip_labels: &[] };

/// What is placed so far. Boxes, labels and lines are filed in the cells they cover and the ring round
/// them, so whatever comes near a line or a box is found in the cells that line or box itself covers.
pub struct Placed<'a> {
    pub g: &'a Picture,
    cell: f64,
    name_lines: &'a [bool],
    pub at: Vec<Option<Point>>,
    /// The names placed, in that order.
    order: Vec<usize>,
    pub name_box: Vec<Rect>,
    name_cells: Grid,
    pub label_box: Vec<Option<Rect>>,
    label_cells: Grid,
    line_cells: Grid,
    cells_of_line: Vec<Vec<Cell>>,
    lines: Vec<Option<Line>>,
    ghost_cells: Grid,
    ghosts: Vec<Option<Ghost>>,
    ghosts_to: Vec<Vec<usize>>,
    last_failed: Option<usize>,
    /// Spots checked so far.
    checks: usize,
    pub spots: Spots,
}

impl<'a> Placed<'a> {
    pub fn new(g: &'a Picture, cell: f64, name_lines: &'a [bool]) -> Self {
        let (n, m) = (g.len(), g.edges.len());
        Self {
            g,
            cell,
            name_lines,
            at: vec![None; n],
            order: Vec::new(),
            name_box: vec![[0.0; 4]; n],
            name_cells: Grid::new(),
            label_box: vec![None; m],
            label_cells: Grid::new(),
            line_cells: Grid::new(),
            cells_of_line: vec![Vec::new(); m],
            lines: vec![None; m],
            ghost_cells: Grid::new(),
            ghosts: Vec::new(),
            ghosts_to: vec![Vec::new(); n],
            last_failed: None,
            checks: 0,
            spots: vec![None; m],
        }
    }

    fn spot(&self, node: usize) -> Point {
        self.at[node].unwrap_or_default()
    }

    /// The names placed that `node` is related to, by line.
    fn placed_relations(&self, node: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.g.lines[node].iter().copied().filter(|(_, other)| self.at[*other].is_some())
    }

    pub fn add_label(&mut self, index: usize, rect: Rect) {
        self.label_box[index] = Some(rect);
        file(&mut self.label_cells, &cells_of(&rect, self.cell, 1), index);
    }

    /// The label of line `index` where its spot is `t`.
    pub fn add_label_at(&mut self, index: usize, t: f64) {
        let ((a, b), Some(size)) = (self.g.edges[index], self.g.labels[index]) else { return };
        self.add_label(index, rect(along(self.spot(a), self.spot(b), t), size, ROOM_GAP / 2.0));
        self.spots[index] = Some(t);
    }

    pub fn drop_label(&mut self, index: usize) {
        if let Some(rect) = self.label_box[index].take() {
            unfile(&mut self.label_cells, &cells_of(&rect, self.cell, 1), index);
        }
    }

    /// Takes a name, its lines and their labels out again; what `place` needs to put them back.
    fn remove(&mut self, node: usize) -> (Point, Vec<PlacedLabel>) {
        let at = self.at[node].take().unwrap_or_default();
        self.order.retain(|other| *other != node);
        unfile(&mut self.name_cells, &cells_of(&self.name_box[node], self.cell, 1), node);
        let mut labels = Vec::new();
        for (index, _) in &self.g.lines[node] {
            if self.lines[*index].take().is_none() {
                continue;
            }
            unfile(&mut self.line_cells, &std::mem::take(&mut self.cells_of_line[*index]), *index);
            if let (Some(rect), Some(t)) = (self.label_box[*index], self.spots[*index].take()) {
                labels.push((*index, rect, t));
                self.drop_label(*index);
            }
        }
        (at, labels)
    }

    /// Puts `node` at `p` with its lines to the names placed and `labels` (from `check`).
    pub fn place(&mut self, node: usize, p: Point, labels: &[PlacedLabel]) {
        self.at[node] = Some(p);
        self.order.push(node);
        self.name_box[node] = rect(p, self.g.sizes[node], ROOM_GAP / 2.0);
        file(&mut self.name_cells, &cells_of(&self.name_box[node], self.cell, 1), node);
        for (index, other) in &self.g.lines[node] {
            let Some(q) = self.at[*other].filter(|_| self.lines[*index].is_none()) else { continue };
            self.lines[*index] = Some(Line::new(p, q));
            self.cells_of_line[*index] = with_ring(&cells_along(p, q, self.cell));
            file(&mut self.line_cells, &self.cells_of_line[*index], *index);
        }
        for (index, rect, t) in labels {
            self.drop_label(*index);
            self.add_label(*index, *rect);
            self.spots[*index] = Some(*t);
        }
        for ghost in std::mem::take(&mut self.ghosts_to[node]) {
            self.ghosts[ghost] = None;
        }
    }

    /// Plans a line from the placed `node` to where `target` is expected.
    fn plan(&mut self, node: usize, target: usize, to: Point) {
        let from = self.spot(node);
        if distance(to, from) < 1.0 {
            return;
        }
        let ghost = self.ghosts.len();
        self.ghosts.push(Some(Ghost { line: Line::new(from, to), from: node, to: target }));
        self.ghosts_to[target].push(ghost);
        file(&mut self.ghost_cells, &with_ring(&cells_along(from, to, self.cell)), ghost);
    }

    /// Everything placed `SPREAD` times as far from `centre`, the planned lines drawn again.
    fn spread(&mut self, centre: Point, guide: &[Point]) {
        let away = |p: Point| [centre[0] + (p[0] - centre[0]) * SPREAD, centre[1] + (p[1] - centre[1]) * SPREAD];
        let old = std::mem::replace(self, Self::new(self.g, self.cell, self.name_lines));
        self.checks = old.checks;
        for node in &old.order {
            self.place(*node, away(old.spot(*node)), &[]);
        }
        for (index, t) in old.spots.iter().enumerate() {
            if let Some(t) = t {
                self.add_label_at(index, *t);
            }
        }
        for ghost in old.ghosts.iter().flatten() {
            self.plan(ghost.from, ghost.to, self.expected(guide, ghost.to));
        }
    }

    /// The guide spot of `node`, moved as its placed relations (else the nearest placed names) moved.
    fn expected(&self, guide: &[Point], node: usize) -> Point {
        let [gx, gy] = guide[node];
        let mut moved: Vec<usize> = self.placed_relations(node).map(|(_, other)| other).collect();
        if moved.is_empty() {
            let far = |other: &usize| distance(guide[*other], [gx, gy]);
            moved.clone_from(&self.order);
            moved.sort_by(|a, b| far(a).total_cmp(&far(b)).then(self.g.rank[*a].cmp(&self.g.rank[*b])));
            moved.truncate(3);
        }
        if moved.is_empty() {
            return [gx, gy];
        }
        let by = |axis: usize| {
            sum(moved.iter().map(|other| self.spot(*other)[axis] - guide[*other][axis])) / moved.len() as f64
        };
        [gx + by(0), gy + by(1)]
    }

    fn near_cells(&self, cells: &[Cell], ghosts: bool) -> Near {
        Near {
            names: filed(&self.name_cells, cells),
            labels: filed(&self.label_cells, cells),
            lines: filed(&self.line_cells, cells),
            ghosts: if ghosts { filed(&self.ghost_cells, cells) } else { Vec::new() },
        }
    }

    /// The free stretches of `p`-`q` for a label of `size`, clear of everything of `near` and `beside`
    /// (the planned lines to `node` left out).
    fn stretches(&self, p: Point, q: Point, size: Size, near: &Near, node: usize, beside: &Beside) -> Vec<(f64, f64)> {
        let half = ROOM_GAP / 2.0;
        let (hw, hh) = (size.0 / 2.0 + half, size.1 / 2.0 + half);
        let d = [q[0] - p[0], q[1] - p[1]];
        // the stretch a label on this line can cover, grown by the clearance: lines outside it are skipped
        let (reach_x, reach_y) = (hw + LINE_CLEARANCE, hh + LINE_CLEARANCE);
        let area = [
            p[0].min(q[0]) - reach_x,
            p[1].min(q[1]) - reach_y,
            p[0].max(q[0]) + reach_x,
            p[1].max(q[1]) + reach_y,
        ];
        let blocked = |line: &Line| match line.misses(&area) {
            true => None,
            false => line.interval(p, d, size.0 / 2.0, size.1 / 2.0),
        };
        let lines = near.lines.iter().filter(|i| Some(**i) != beside.skip_line).filter_map(|i| self.lines[*i].as_ref());
        let mut taken: Vec<(f64, f64)> = lines.chain(beside.lines).filter_map(blocked).collect();
        let labels = near.labels.iter().filter(|i| !beside.skip_labels.contains(i));
        let boxes = near.names.iter().map(|i| &self.name_box[*i]).chain(labels.filter_map(|i| self.label_box[*i].as_ref()));
        taken.extend(boxes.chain(beside.boxes).filter_map(|other| box_interval(p, d, other, hw, hh)));
        let margin = 1.0 / hypot(d[0], d[1]).max(1.0);
        let free = free_stretches(&taken, margin);
        if free.is_empty() || near.ghosts.is_empty() {
            return free;
        }
        // the planned lines only when the rest leaves room (most spots fail before)
        let ghosts = near.ghosts.iter().filter_map(|i| self.ghosts[*i].as_ref()).filter(|ghost| ghost.to != node);
        taken.extend(ghosts.filter_map(|ghost| blocked(&ghost.line)));
        free_stretches(&taken, margin)
    }

    /// A free spot for the label of `p`-`q`, nearest `p` (`from_p`) or `q`: the part of the way from `p`, and
    /// the label's box.
    #[allow(clippy::too_many_arguments)]
    fn free_spot(&self, p: Point, q: Point, size: Size, near: &Near, node: usize, beside: &Beside, from_p: bool) -> Option<(f64, Rect)> {
        let half = ROOM_GAP / 2.0;
        let free = self.stretches(p, q, size, near, node, beside);
        let t = spot_near_end(&free, distance(q, p), from_p)?;
        Some((t, around(along(p, q, t), size.0 / 2.0 + half, size.1 / 2.0 + half)))
    }

    /// `node` at `p` with its lines to the names already placed: how many problems (counting stops at
    /// `limit`), and each new or moved label. A label already placed that is in the way slides along its own
    /// line to another free spot.
    pub fn check(&mut self, node: usize, p: Point, ghosts: bool, limit: usize) -> (usize, Vec<PlacedLabel>) {
        self.checks += 1;
        let g = self.g;
        let (w, h) = g.sizes[node];
        let mine = rect(p, (w, h), ROOM_GAP / 2.0);
        let near = self.near_cells(&cells_of(&mine, self.cell, 0), ghosts);
        let mut bad = near.names.iter().filter(|other| overlap(&mine, &self.name_box[**other])).count();
        if bad >= limit {
            return (bad, Vec::new());
        }
        // labels in the way that must slide along their lines
        let covers = |i: &usize| self.label_box[*i].is_some_and(|label| overlap(&mine, &label));
        let mut moving: Vec<usize> = near.labels.iter().copied().filter(covers).collect();
        let on = |line: &Line| line.near(p, w / 2.0, h / 2.0);
        bad += near.lines.iter().filter(|i| self.name_lines[**i] && self.lines[**i].as_ref().is_some_and(on)).count();
        if bad >= limit {
            return (bad, Vec::new());
        }
        let planned = near.ghosts.iter().filter_map(|i| self.ghosts[*i].as_ref());
        bad += planned.filter(|ghost| ghost.to != node && on(&ghost.line)).count();
        if bad >= limit {
            return (bad, Vec::new());
        }
        struct New {
            length: f64,
            index: usize,
            other: usize,
            q: Point,
            line: Line,
            near: Near,
        }
        let mut new: Vec<New> = Vec::new();
        for (index, other) in self.placed_relations(node) {
            let q = self.spot(other);
            let near = self.near_cells(&cells_along(p, q, self.cell), ghosts);
            new.push(New { length: distance(q, p), index, other, q, line: Line::new(p, q), near });
        }
        new.sort_by(|a, b| a.length.total_cmp(&b.length).then(a.index.cmp(&b.index)));
        for New { index, other, line, near, .. } in &new {
            if self.name_lines[*index] {
                let hit = |third: &usize| {
                    let (tw, th) = g.sizes[*third];
                    third != other && line.near(self.spot(*third), tw / 2.0, th / 2.0)
                };
                bad += near.names.iter().filter(|third| hit(third)).count();
                if bad >= limit {
                    return (bad, Vec::new());
                }
            }
            for found in &near.labels {
                if !moving.contains(found) && self.label_box[*found].is_some_and(|label| near_rect(line, &label)) {
                    moving.push(*found);
                }
            }
        }
        if moving.len() > SLIDES {
            return (bad + moving.len(), Vec::new());
        }
        moving.sort_unstable();
        // the label that found no room at the last spot tried first: most spots fail on the same one
        new.sort_by_key(|line| Some(line.index) != self.last_failed);
        let mut labels: Vec<PlacedLabel> = Vec::new();
        let mut boxes = vec![mine];
        let count = |name: usize| g.lines[name].len();
        for New { index, other, q, near, .. } in &new {
            let Some(size) = g.labels[*index] else { continue };
            let siblings: Vec<Line> = new.iter().filter(|line| line.index != *index).map(|line| line.line).collect();
            let beside = Beside { skip_line: None, lines: &siblings, boxes: &boxes, skip_labels: &moving };
            let Some((t, label)) = self.free_spot(p, *q, size, near, node, &beside, count(node) >= count(*other)) else {
                self.last_failed = Some(*index);
                bad += 1;
                if bad >= limit {
                    return (bad, Vec::new());
                }
                continue;
            };
            labels.push((*index, label, if g.edges[*index].0 == node { t } else { 1.0 - t }));
            boxes.push(label);
        }
        let new_lines: Vec<Line> = new.iter().map(|line| line.line).collect();
        for index in moving.iter().copied() {
            let ((a, b), Some(size)) = (g.edges[index], g.labels[index]) else { continue };
            let (pa, pb) = (self.spot(a), self.spot(b));
            let near = self.near_cells(&cells_along(pa, pb, self.cell), ghosts);
            let beside = Beside { skip_line: Some(index), lines: &new_lines, boxes: &boxes, skip_labels: &moving };
            let Some((t, label)) = self.free_spot(pa, pb, size, &near, node, &beside, count(a) >= count(b)) else {
                bad += 1;
                if bad >= limit {
                    return (bad, Vec::new());
                }
                continue;
            };
            labels.push((index, label, t));
            boxes.push(label);
        }
        if bad > 0 {
            return (bad, Vec::new());
        }
        // a label that slid must clear the new labels too, and the new lines the labels that slid
        let clash = |k: usize| labels[..k].iter().any(|(_, other, _)| overlap(&labels[k].1, other));
        if (0..labels.len()).any(clash) {
            return (1, Vec::new());
        }
        (0, labels)
    }

    /// `_slide_labels`: every label at the free spot nearest the end of its line with more relations.
    pub fn slide_labels(&mut self) {
        let g = self.g;
        let count = |name: usize| g.lines[name].len();
        // twice: a label that slid may leave room nearer for one looked at before it
        for index in (0..g.edges.len()).chain(0..g.edges.len()) {
            let ((a, b), Some(size)) = (g.edges[index], g.labels[index]) else { continue };
            let (Some(old), Some(t)) = (self.label_box[index], self.spots[index]) else { continue };
            let (pa, pb) = (self.spot(a), self.spot(b));
            self.drop_label(index);
            let near = self.near_cells(&cells_along(pa, pb, self.cell), false);
            let free = self.stretches(pa, pb, size, &near, a, &Beside { skip_line: Some(index), ..NOTHING });
            let from_a = count(a) >= count(b);
            let new = spot_near_end(&free, distance(pb, pa), from_a).filter(|new| {
                let here = free.iter().any(|(lo, hi)| *lo <= t && t <= *hi);
                !here || if from_a { *new < t } else { *new > t }
            });
            match new {
                Some(new) => self.add_label_at(index, new),
                None => self.add_label(index, old),
            }
        }
    }

    /// The drawn size (the larger of the width and `aspect` times the height) of what is placed; `centre`:
    /// of the area centred on that name.
    fn extent(&self, aspect: f64, centre: Option<usize>) -> f64 {
        let (width, height) = self.size(centre);
        width.max(aspect * height)
    }

    fn size(&self, centre: Option<usize>) -> Size {
        let names = self.order.iter().map(|node| self.name_box[*node]);
        let boxes: Vec<Rect> = names.chain(self.label_box.iter().flatten().copied()).collect();
        centred_size(&boxes, centre.map(|node| self.spot(node)))
    }
}

fn file(grid: &mut Grid, cells: &[Cell], what: usize) {
    for cell in cells {
        grid.entry(*cell).or_default().push(what);
    }
}

fn unfile(grid: &mut Grid, cells: &[Cell], what: usize) {
    for cell in cells {
        if let Some(filed) = grid.get_mut(cell) {
            filed.retain(|other| *other != what);
        }
    }
}

// ─── The ring of a focus's relations ────────────────────────────────────────

/// The ring through the focus's relations round it, by angle; between two of them its distance goes
/// linearly from one's to the other's.
pub struct FocusRing {
    centre: Point,
    points: Vec<(f64, f64)>,
}

impl FocusRing {
    pub fn new(centre: Point, relations: impl Iterator<Item = Point>) -> Option<Self> {
        let turned = |p: Point| (mod_turn((p[1] - centre[1]).atan2(p[0] - centre[0])), distance(p, centre));
        let mut points: Vec<(f64, f64)> = relations.map(turned).collect();
        points.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        (!points.is_empty()).then_some(Self { centre, points })
    }

    /// `p` is not further from the centre than the ring is in that direction.
    pub fn holds(&self, p: Point) -> bool {
        let far = distance(p, self.centre);
        let count = self.points.len();
        if count == 1 {
            return far <= self.points[0].1;
        }
        let theta = mod_turn((p[1] - self.centre[1]).atan2(p[0] - self.centre[0]));
        let after = self.points.partition_point(|(t, _)| *t < theta) % count;
        let ((t0, r0), (t1, r1)) = (self.points[(after + count - 1) % count], self.points[after]);
        let share = mod_turn(theta - t0) / or(mod_turn(t1 - t0), TURN);
        far <= r0 + (r1 - r0) * share
    }
}

// ─── One name at a time ─────────────────────────────────────────────────────

pub struct Guide<'a> {
    /// Where the names are expected.
    pub at: &'a [Point],
    /// Placed first, where the guide puts it.
    pub root: Option<usize>,
    /// The first names in the order to place them; the others by how related they are.
    pub order: Option<&'a [usize]>,
    /// The picture is built round `root` (the focus): no other name nearer it than its own relations.
    pub centred: bool,
}

pub struct Attempt {
    pub at: Vec<Point>,
    pub spots: Spots,
    /// How many spots were checked.
    pub checks: usize,
}

struct Candidate {
    rank: f64,
    at: Point,
    ray: Option<usize>,
}

/// A direction out from the busiest placed relation.
struct Ray {
    to: Point,
    /// What a name on it needs behind its label.
    behind: f64,
}

struct Candidates {
    list: Vec<Candidate>,
    rays: Vec<Ray>,
    /// The busiest placed relation, and the line to it.
    anchor: Option<(usize, usize)>,
}

struct Placing<'a> {
    placed: Placed<'a>,
    guide: &'a [Point],
    root: usize,
    /// The focus's own relations.
    own: Vec<bool>,
    centred: bool,
    aspect: f64,
    grow_ray: f64,
    /// Spots round a point: the way there and its distance.
    pattern: Vec<(Point, f64)>,
}

/// The names placed one by one; None as soon as the picture reaches past `give_up`.
pub fn place_one_by_one(
    g: &Picture,
    guide: &Guide,
    name_lines: &[bool],
    cell: f64,
    aspect: f64,
    give_up: Option<f64>,
    grow_ray: f64,
) -> Option<Attempt> {
    let busiest = || (0..g.len()).max_by_key(|node| (g.lines[*node].len(), g.rank[*node])).unwrap_or(0);
    let root = guide.root.unwrap_or_else(busiest);
    let mut own = vec![false; g.len()];
    if guide.centred {
        g.near[root].iter().for_each(|other| own[*other] = true);
    }
    let (w, h) = span(guide.at);
    let mut placing = Placing {
        placed: Placed::new(g, cell, name_lines),
        guide: guide.at,
        root,
        own,
        centred: guide.centred,
        aspect,
        grow_ray,
        pattern: pattern(w.max(h).max(1.0)),
    };
    placing.run(guide.order, give_up)
}

fn pattern(size: f64) -> Vec<(Point, f64)> {
    let mut spots = vec![([0.0, 0.0], 0.0)];
    let mut radius = STEP;
    while radius <= REACH * size {
        let count = ((TURN * radius / STEP) as usize).clamp(8, 32);
        let offset = (PI / count as f64) * (spots.len() % 2) as f64;
        for k in 0..count {
            let theta = offset + TURN * k as f64 / count as f64;
            spots.push(([radius * theta.cos(), radius * theta.sin()], radius));
        }
        radius = if radius < 10.0 * STEP { radius + STEP } else { radius * GROW };
    }
    spots
}

impl Placing<'_> {
    fn run(&mut self, order: Option<&[usize]>, give_up: Option<f64>) -> Option<Attempt> {
        let g = self.placed.g;
        let centre = Some(self.root).filter(|_| self.centred);
        let mut left = vec![true; g.len()];
        let mut placed_relations = vec![0_usize; g.len()];
        let mut trouble = false;
        let mut current = Some(self.root);
        while let Some(node) = current {
            left[node] = false;
            let mut chosen = None;
            let mut candidates = Candidates { list: Vec::new(), rays: Vec::new(), anchor: None };
            for _ in 0..=REGROW {
                candidates = self.candidates(node, None);
                // the nearest spot keeping the planned lines clear, else the nearest at all
                chosen = self.search(node, &candidates, candidates.list.len(), true, usize::MAX);
                if chosen.is_none() {
                    chosen = self.search(node, &candidates, UNPLANNED, false, usize::MAX);
                }
                if chosen.is_some() || self.placed.order.len() < 2 {
                    break;
                }
                // no room anywhere near: what is placed so far spreads out and the name tries again
                self.placed.spread(self.placed.spot(self.root), self.guide);
            }
            let (at, labels) = chosen.unwrap_or_else(|| {
                trouble = true;
                let mut best: Option<(usize, Point, Vec<PlacedLabel>)> = None;
                for spot in candidates.list.iter().take(FALLBACK) {
                    let limit = best.as_ref().map_or(usize::MAX, |b| b.0);
                    let (bad, labels) = self.placed.check(node, spot.at, false, limit);
                    if bad < limit {
                        best = Some((bad, spot.at, labels));
                    }
                }
                best.map_or((self.guide[node], Vec::new()), |(_, at, labels)| (at, labels))
            });
            self.placed.place(node, at, &labels);
            if give_up.is_some_and(|limit| self.placed.extent(self.aspect, centre) - ROOM_GAP > limit) {
                return None;
            }
            for (_, other) in &g.lines[node] {
                placed_relations[*other] += 1;
                if self.placed.at[*other].is_none() {
                    let to = self.placed.expected(self.guide, *other);
                    self.placed.plan(node, *other, to);
                }
            }
            let key = |other: &usize| {
                let count = placed_relations[*other];
                (count > 0, g.lines[*other].len(), count, std::cmp::Reverse(g.rank[*other]))
            };
            current = order.and_then(|order| order.iter().copied().find(|other| left[*other]));
            current = current.or_else(|| (0..g.len()).filter(|other| left[*other]).max_by_key(key));
        }
        if !trouble {
            self.pull_in();
        }
        let at = (0..g.len()).map(|node| self.placed.spot(node)).collect();
        Some(Attempt { at, spots: std::mem::take(&mut self.placed.spots), checks: self.placed.checks })
    }

    /// Spots to try for `node`, best first. `target`: where to look first instead of where the guide
    /// expects it.
    fn candidates(&self, node: usize, target: Option<Point>) -> Candidates {
        let (placed, g) = (&self.placed, self.placed.g);
        let [ex, ey] = target.unwrap_or_else(|| match node == self.root {
            true => self.guide[node],
            false => placed.expected(self.guide, node),
        });
        let mut list: Vec<Candidate> =
            self.pattern.iter().map(|([x, y], r)| Candidate { rank: *r, at: [ex + x, ey + y], ray: None }).collect();
        let relations: Vec<(usize, usize)> = placed.placed_relations(node).collect();
        let busiest = relations.iter().map(|(_, other)| *other).max_by_key(|other| (g.lines[*other].len(), g.rank[*other]));
        let anchor = busiest.filter(|_| node != self.root);
        let mut rays = Vec::new();
        let Some(anchor) = anchor else {
            return Candidates { list, rays, anchor: None };
        };
        let anchor_line = relations.iter().find(|(_, other)| *other == anchor).map_or(0, |(index, _)| *index);
        let ends: Vec<Point> = relations.iter().map(|(_, other)| placed.spot(*other)).collect();
        // out from the busiest placed relation, turned a little or more: the name moves out along its line,
        // the label gets room nearer that relation
        let [ax, ay] = placed.spot(anchor);
        let (vx, vy) = (ex - ax, ey - ay);
        let base = hypot(vx, vy);
        let heading = if base > 1.0 { vy.atan2(vx) } else { 0.0 };
        let far = (2.5 * base).max(base + 1500.0);
        let label = g.labels[anchor_line].unwrap_or_default();
        if ends.len() == 1 {
            list.clear();
        }
        let small = (1..=TURN_STEPS).map(|k| TURN_STEP * f64::from(k));
        let turns = small.chain(WIDE_TURNS).flat_map(|turn| [-turn, turn]);
        for turn in std::iter::once(0.0).chain(turns).chain([PI]) {
            let theta: f64 = heading + turn;
            let (ux, uy) = (theta.cos(), theta.sin());
            let along = reach(ux, uy, label) + ROOM_GAP;
            let (ext_a, ext_n) = (reach(ux, uy, g.sizes[anchor]), reach(ux, uy, g.sizes[node]));
            let ray = rays.len();
            rays.push(Ray { to: [ax + ux * far, ay + uy * far], behind: ext_n + along + ROOM_GAP });
            let mut distance = ext_a + ext_n + 2.0 * LINE_CLEARANCE + if label.0 != 0.0 { 2.0 * along } else { 0.0 };
            let penalty = turn.abs() * base * 0.5;
            while distance <= far {
                let (x, y) = (ax + ux * distance, ay + uy * distance);
                list.push(Candidate { rank: hypot(x - ex, y - ey) + penalty, at: [x, y], ray: Some(ray) });
                distance *= self.grow_ray;
            }
        }
        let count = ends.len() as f64;
        if ends.len() > 1 {
            // round the middle of its placed relations too: its lines short
            let (bx, by) = (sum(ends.iter().map(|p| p[0])) / count, sum(ends.iter().map(|p| p[1])) / count);
            list.extend(self.pattern.iter().take(MIDDLE).map(|([x, y], _)| Candidate {
                rank: hypot(bx + x - ex, by + y - ey),
                at: [bx + x, by + y],
                ray: None,
            }));
        }
        // nearest the guide spot first, then by the length of its lines; a name with relations still to
        // place keeps nearer its guide spot (the room round it is planned for them)
        let weight = 1.0 + 0.5 * (g.lines[node].len() - relations.len()) as f64;
        for spot in &mut list {
            spot.rank = spot.rank * weight + SHORTER * sum(ends.iter().map(|p| distance(spot.at, *p))) / count;
        }
        list.sort_by(|a, b| a.rank.total_cmp(&b.rank));
        Candidates { list, rays, anchor: Some((anchor, anchor_line)) }
    }

    /// The best of the first `high` candidates where `node` fits: first among spots at least `COARSE` apart
    /// (at most `tries` of them), then among the better ones near the spot found.
    fn search(&mut self, node: usize, candidates: &Candidates, high: usize, ghosts: bool, tries: usize) -> Option<(Point, Vec<PlacedLabel>)> {
        let list = &candidates.list[..high.min(candidates.list.len())];
        // built round a focus: a name not related to it stays outside the ring of the focus's relations
        let outside = self.centred && node != self.root && !self.own[node];
        let ring = self.placed.at[self.root].filter(|_| outside).and_then(|centre| {
            let own = (0..self.own.len()).filter(|other| self.own[*other]);
            FocusRing::new(centre, own.filter_map(|other| self.placed.at[other]))
        });
        let mut room: HashMap<usize, Vec<f64>> = HashMap::new(); // where the free stretches of a ray begin
        let mut fits = |placed: &mut Placed, spot: &Candidate| {
            if ring.as_ref().is_some_and(|ring| ring.holds(spot.at)) {
                return None;
            }
            if let (Some(ray), Some((anchor, line))) = (spot.ray, candidates.anchor) {
                // a spot on a ray only when the anchor's label finds room on it before the name
                if let Some(size) = placed.g.labels[line] {
                    let (from, Ray { to, behind }) = (placed.spot(anchor), &candidates.rays[ray]);
                    let free = room.entry(ray).or_insert_with(|| {
                        let near = placed.near_cells(&cells_along(from, *to, placed.cell), ghosts);
                        let length = distance(*to, from);
                        placed.stretches(from, *to, size, &near, node, &NOTHING).iter().map(|(lo, _)| lo * length).collect()
                    });
                    let reach = distance(spot.at, from) - behind;
                    if !free.iter().any(|lo| *lo <= reach) {
                        return None;
                    }
                }
            }
            let (bad, labels) = placed.check(node, spot.at, ghosts, 1);
            (bad == 0).then_some(labels)
        };
        let mut kept: HashMap<Cell, Vec<Point>> = HashMap::new();
        let mut tries = tries;
        for spot in list {
            let [x, y] = spot.at;
            let (gx, gy) = (floor_div(x, COARSE), floor_div(y, COARSE));
            let close = |[kx, ky]: &Point| (x - kx) * (x - kx) + (y - ky) * (y - ky) < COARSE * COARSE;
            let cells = (gx - 1..=gx + 1).flat_map(|cx| (gy - 1..=gy + 1).map(move |cy| (cx, cy)));
            if cells.filter_map(|cell| kept.get(&cell)).flatten().any(close) {
                continue;
            }
            kept.entry((gx, gy)).or_default().push(spot.at);
            if tries == 0 {
                return None;
            }
            tries -= 1;
            let Some(labels) = fits(&mut self.placed, spot) else { continue };
            for finer in list.iter().take_while(|finer| finer.rank < spot.rank) {
                if distance(finer.at, spot.at) <= 1.5 * COARSE {
                    if let Some(labels) = fits(&mut self.placed, finer) {
                        return Some((finer.at, labels));
                    }
                }
            }
            return Some((spot.at, labels));
        }
        None
    }

    /// `node` and the names related to it alone (they move with it).
    fn group_of(&self, node: usize) -> Vec<usize> {
        let g = self.placed.g;
        let mut alone: Vec<usize> =
            g.near[node].iter().copied().filter(|other| g.lines[*other].len() == 1 && *other != self.root).collect();
        g.sort_by_name(&mut alone);
        alone.insert(0, node);
        alone
    }

    /// The name to move for `side` (left, top, right, bottom) and how far what moves with it reaches past
    /// everything else there.
    fn outermost(&self, side: usize) -> Option<(usize, f64)> {
        let (placed, g) = (&self.placed, self.placed.g);
        let sign = if side < 2 { 1.0 } else { -1.0 };
        // (how far out, a name, its order, which)
        let mut items: Vec<(f64, bool, usize, usize)> =
            placed.order.iter().map(|node| (sign * placed.name_box[*node][side], true, g.rank[*node], *node)).collect();
        let labels = placed.label_box.iter().enumerate().filter_map(|(i, rect)| rect.map(|rect| (i, rect)));
        items.extend(labels.map(|(i, rect)| (sign * rect[side], false, i, i)));
        items.sort_by(|a, b| a.0.total_cmp(&b.0).then((a.1, a.2).cmp(&(b.1, b.2))));
        let (first, is_name, _, what) = *items.first()?;
        let mut node = what;
        if !is_name {
            // a label: the end of its line with fewer relations moves
            let (a, b) = g.edges[what];
            let key = |name: usize| (g.lines[name].len(), g.rank[name]);
            node = if key(a) < key(b) { a } else { b };
        }
        if g.lines[node].len() == 1 {
            node = g.lines[node][0].1; // a name alone with its relation
        }
        if node == self.root {
            return None;
        }
        let moving = self.group_of(node);
        let moves = |is_name: bool, what: usize| match is_name {
            true => moving.contains(&what),
            false => moving.contains(&g.edges[what].0) || moving.contains(&g.edges[what].1),
        };
        let rest = items.iter().find(|(_, is_name, _, what)| !moves(*is_name, *what));
        Some((node, rest.map_or(0.0, |rest| rest.0 - first)))
    }

    /// Half way from where a name is to near the middle of its relations, a step towards the root.
    fn nearer(&self, node: usize, [x, y]: Point) -> Point {
        let [rx, ry] = self.placed.spot(self.root);
        let ends: Vec<Point> = self.placed.placed_relations(node).map(|(_, other)| self.placed.spot(other)).collect();
        let count = ends.len() as f64;
        let (mx, my) = (sum(ends.iter().map(|p| p[0])) / count, sum(ends.iter().map(|p| p[1])) / count);
        let (mx, my) = (mx + (rx - mx) * 0.3, my + (ry - my) * 0.3);
        [x + (mx - x) * 0.5, y + (my - y) * 0.5]
    }

    /// `_pull_in`: the name that reaches furthest past the rest on one side moves nearer its relations, while
    /// that makes the picture smaller.
    fn pull_in(&mut self) {
        let centre = Some(self.root).filter(|_| self.centred);
        let mut tried: HashSet<usize> = HashSet::new();
        let mut budget = PULL_TRIES;
        while budget > 0 {
            let (width, height) = self.placed.size(centre);
            let mut todo: Vec<usize> = Vec::new();
            for side in if width >= self.aspect * height { [0, 2] } else { [1, 3] } {
                if let Some((node, gain)) = self.outermost(side) {
                    if !tried.contains(&node) && gain > PULL_GAIN && !todo.contains(&node) {
                        todo.push(node);
                    }
                }
            }
            if todo.is_empty() {
                break;
            }
            for node in todo {
                budget = budget.saturating_sub(1);
                tried.insert(node);
                let before = self.placed.extent(self.aspect, centre);
                let group = self.group_of(node);
                let mut old: HashMap<usize, (Point, Vec<PlacedLabel>)> = HashMap::new();
                for member in group.iter().rev() {
                    old.insert(*member, self.placed.remove(*member));
                }
                let mut done: Vec<(usize, Vec<PlacedLabel>)> = Vec::new(); // (name, labels that slid for it)
                for member in group.iter().copied() {
                    if self.placed.placed_relations(member).next().is_none() {
                        break; // nothing placed to hang from (a group on its own): it stays
                    }
                    let here = old[&member].0;
                    let target = if member == node {
                        self.nearer(node, here)
                    } else {
                        let (p, from) = (self.placed.spot(node), old[&node].0);
                        [p[0] + here[0] - from[0], p[1] + here[1] - from[1]]
                    };
                    let candidates = self.candidates(member, Some(target));
                    let all = candidates.list.len();
                    let Some((at, labels)) = self.search(member, &candidates, all, false, PULL_SPOTS) else { break };
                    let (a, b) = (&self.placed.label_box, &self.placed.spots);
                    let slid = labels.iter().filter_map(|(i, ..)| Some((*i, a[*i]?, b[*i]?))).collect();
                    self.placed.place(member, at, &labels);
                    done.push((member, slid));
                }
                if done.len() == group.len() && self.placed.extent(self.aspect, centre) < before * 0.999 {
                    tried.clear();
                    tried.insert(node);
                    continue;
                }
                // undo: what moved goes back, the labels that slid for it slide back
                for (member, slid) in done.into_iter().rev() {
                    self.placed.remove(member);
                    for (index, rect, t) in slid {
                        self.placed.drop_label(index);
                        self.placed.add_label(index, rect);
                        self.placed.spots[index] = Some(t);
                    }
                }
                for member in group {
                    if let Some((at, labels)) = old.remove(&member) {
                        self.placed.place(member, at, &labels);
                    }
                }
            }
        }
    }
}
