//! The room pass (`_make_room`): names move until no name box or label covers another, no label is touched
//! by a line that is not its own and no line runs through a name it does not end at. Cheapest first: a
//! label takes another spot on its line, one name moves, room is made round one problem, the picture grows.

use super::geometry::*;
use super::Picture;
use std::collections::HashSet;

/// A problem growing cannot fix: a name or label nearer a line than this share of the room it needs, two
/// lines from one name less than this sine apart.
const STUCK: f64 = 0.05;
/// How far such an end turns round the shared name (radians).
const STUCK_TURN: f64 = 0.21;
/// Two lines from one name that only growing this many times over would part turn apart too.
const TURN_NEED: f64 = 4.0;
/// One growth step.
const GROW: f64 = 1.08;
const GROW_MAX: f64 = 1.5;
const GROW_ROUNDS: usize = 90;
/// Single names are moved out of the way while at most this many problems are left ...
const RELOCATE_MAX: usize = 40;
/// ... and until this many tries in a row left as many problems.
const RELOCATE_TRIES: usize = 3;
/// While more problems are left, only those needing this many times the growth most others need are tried.
const HARD_NEED: f64 = 3.0;
/// Spots tried for single names in one layout, in all.
const RELOCATE_BUDGET: usize = 800;
const RELOCATE_NAMES: usize = 12;
const RELOCATE_MAX_LINES: usize = 12;
const SHRINK_STEPS: usize = 5;

/// Where along each line its label sits.
pub type Spots = Vec<Option<f64>>;

/// Grid cells at least half the widest box plus the clearance: whatever a label on a line can touch is
/// filed in a cell next to one the line passes through.
pub fn room_cell(g: &Picture) -> f64 {
    let sizes = g.sizes.iter().chain(g.labels.iter().flatten());
    high(sizes.map(|(w, h)| w.max(*h))) / 2.0 + LINE_CLEARANCE + ROOM_GAP
}

#[derive(Clone)]
struct Problem {
    /// About how many times bigger the picture must get to clear it.
    need: f64,
    names: Vec<usize>,
    /// What would fix it.
    moves: Vec<(usize, f64, f64)>,
}

/// One look at the picture: the problems, the moves for those growing cannot fix, every label's spot.
#[derive(Clone)]
struct Look {
    report: Vec<Problem>,
    moves: Vec<Point>,
    spots: Spots,
}

impl Look {
    fn found(&self) -> usize {
        self.report.len()
    }

    fn settle(&mut self, need: f64, names: &[usize], moves: Vec<(usize, f64, f64)>, stuck: bool) {
        if stuck {
            for (node, dx, dy) in &moves {
                self.moves[*node][0] += dx;
                self.moves[*node][1] += dy;
            }
        }
        self.report.push(Problem { need, names: names.to_vec(), moves });
    }

    /// The need in the middle of all, and the steps' limits kept.
    fn growth(&self) -> f64 {
        self.middle_need().clamp(GROW, GROW_MAX)
    }

    fn middle_need(&self) -> f64 {
        let mut needs: Vec<f64> = self.report.iter().map(|p| p.need).collect();
        needs.sort_by(f64::total_cmp);
        needs.get(needs.len() / 2).copied().unwrap_or(GROW)
    }

    fn worst_first(&self) -> Vec<&Problem> {
        let mut worst: Vec<&Problem> = self.report.iter().collect();
        worst.sort_by(|a, b| b.need.total_cmp(&a.need));
        worst
    }
}

/// A line's grid cells and geometry, kept while its ends stay (most lines do not move between two looks).
#[derive(Clone)]
struct Seen {
    ends: (Point, Point),
    line: Line,
    cells: Vec<Cell>,
}

/// What a box is: a name, or the label of a line.
#[derive(Clone, Copy)]
enum Owner {
    Name(usize),
    Label(usize),
}

struct Room<'a> {
    g: &'a Picture,
    /// Lines that must stay clear of the names they do not end at.
    name_lines: &'a [bool],
    /// The focus: never moved by itself.
    pinned: Option<usize>,
    cell: f64,
    seen: Vec<Option<Seen>>,
    /// Spots that may still be tried for single names.
    budget: usize,
}

/// The way from a line to a point near it.
struct Away {
    x: f64,
    y: f64,
    /// How much nearer than the clearance a box there is.
    short: f64,
    /// Where along the line the nearest point is.
    s: f64,
    distance: f64,
}

fn away_from_line(c: Point, p: Point, q: Point, half_w: f64, half_h: f64) -> Away {
    let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
    let length2 = dx * dx + dy * dy;
    let s = match length2 < 1e-12 {
        true => 0.0,
        false => (((c[0] - p[0]) * dx + (c[1] - p[1]) * dy) / length2).max(0.0).min(1.0),
    };
    let (ox, oy) = (c[0] - (p[0] + s * dx), c[1] - (p[1] + s * dy));
    let distance = hypot(ox, oy);
    let [x, y] = if distance > 1e-6 { [ox / distance, oy / distance] } else { unit(-dy, dx) };
    let need = x.abs() * half_w + y.abs() * half_h + LINE_CLEARANCE;
    Away { x, y, short: (need - distance).max(0.0) + 1.0, s, distance }
}

pub fn has_problems(g: &Picture, at: &[Point], name_lines: &[bool]) -> bool {
    Room::new(g, name_lines, None).look(at, &vec![None; g.edges.len()], false).found() > 0
}

/// The names moved until everything has its room, and the spot of every label. `spots`: where labels sit
/// already (kept while they stay free).
pub fn make_room(g: &Picture, at: Vec<Point>, name_lines: &[bool], pinned: Option<usize>, spots: Spots) -> (Vec<Point>, Spots) {
    let start = at.clone();
    let (mut at, spots) = Room::new(g, name_lines, pinned).grow_and_shrink(at, spots, &start);
    if let Some(pinned) = pinned {
        // growing moved everything round the middle of the picture: the focus goes back where it was
        let (dx, dy) = (start[pinned][0] - at[pinned][0], start[pinned][1] - at[pinned][1]);
        for p in &mut at {
            *p = [p[0] + dx, p[1] + dy];
        }
    }
    (at, spots)
}

impl<'a> Room<'a> {
    fn new(g: &'a Picture, name_lines: &'a [bool], pinned: Option<usize>) -> Self {
        Self { g, name_lines, pinned, cell: room_cell(g), seen: vec![None; g.edges.len()], budget: RELOCATE_BUDGET }
    }

    /// The line `index` as it lies now.
    fn line(&mut self, index: usize, at: &[Point]) -> &Seen {
        let (a, b) = self.g.edges[index];
        let ends = (at[a], at[b]);
        if self.seen[index].as_ref().is_none_or(|seen| seen.ends != ends) {
            let fresh = Seen { ends, line: Line::new(ends.0, ends.1), cells: cells_along(ends.0, ends.1, self.cell) };
            self.seen[index] = Some(fresh);
        }
        self.seen[index].as_ref().expect("just filled")
    }

    /// The cells within `reach` of `p`.
    fn cells_near(&self, p: Point, reach: f64) -> Vec<Cell> {
        let of = |v: f64| (v / self.cell).floor() as i64;
        let (y0, y1) = (of(p[1] - reach), of(p[1] + reach));
        (of(p[0] - reach)..=of(p[0] + reach)).flat_map(|gx| (y0..=y1).map(move |gy| (gx, gy))).collect()
    }

    /// `_room_round`. `turn`: two lines from one name that growing would part only at many times the size
    /// turn apart too.
    fn look(&mut self, at: &[Point], spots: &Spots, turn: bool) -> Look {
        let g = self.g;
        let half = ROOM_GAP / 2.0;
        let mut look = Look { report: Vec::new(), moves: vec![[0.0, 0.0]; g.len()], spots: vec![None; g.edges.len()] };
        let mut geos: Vec<Line> = Vec::with_capacity(g.edges.len());
        let mut line_cells: Vec<Vec<Cell>> = Vec::with_capacity(g.edges.len());
        let mut line_grid = Grid::new();
        for index in 0..g.edges.len() {
            let seen = self.line(index, at);
            for cell in &seen.cells {
                line_grid.entry(*cell).or_default().push(index);
            }
            geos.push(seen.line);
            line_cells.push(seen.cells.clone());
        }
        let mut grid = BoxGrid::new(self.cell);
        let mut owners: Vec<Owner> = Vec::new();
        for (node, size) in g.sizes.iter().enumerate() {
            grid.add(rect(at[node], *size, half));
            owners.push(Owner::Name(node));
        }
        // two names
        for p in 0..g.len() {
            for q in grid.hits(&grid.boxes[p]).into_iter().filter(|q| *q > p) {
                self.part_boxes(&mut look, at, owners[p], &grid.boxes[p], owners[q], &grid.boxes[q]);
            }
        }
        // a line through a name it does not end at
        if self.name_lines.contains(&true) {
            for (node, (w, h)) in g.sizes.iter().copied().enumerate() {
                let c = at[node];
                for index in filed(&line_grid, &self.cells_near(c, w.max(h) / 2.0 + LINE_CLEARANCE)) {
                    let (a, b) = g.edges[index];
                    if node == a || node == b || !self.name_lines[index] || !geos[index].near(c, w / 2.0, h / 2.0) {
                        continue;
                    }
                    let away = away_from_line(c, at[a], at[b], w / 2.0, h / 2.0);
                    let Away { x, y, short, s, distance } = away;
                    // the name steps off the line, the line a little the other way (the name all the way
                    // when it sits on the line: growing never takes it off)
                    let stuck = distance <= STUCK * (short + distance);
                    let moves = if stuck {
                        vec![(node, x * short, y * short)]
                    } else {
                        vec![
                            (node, x * short * 0.6, y * short * 0.6),
                            (a, -x * short * 0.4 * (1.0 - s), -y * short * 0.4 * (1.0 - s)),
                            (b, -x * short * 0.4 * s, -y * short * 0.4 * s),
                        ]
                    };
                    look.settle((short + distance) / distance.max(1e-9), &[node, a, b], moves, stuck);
                }
            }
        }
        // every label, the shortest lines first: a free spot on its line, else what is in the way gets moves
        let length = |index: usize| distance(at[g.edges[index].1], at[g.edges[index].0]);
        let mut todo: Vec<(f64, usize, Size)> =
            g.labels.iter().enumerate().filter_map(|(i, size)| size.map(|size| (length(i), i, size))).collect();
        todo.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (length, index, (w, h)) in todo {
            let (a, b) = g.edges[index];
            let (pa, d) = (at[a], [at[b][0] - at[a][0], at[b][1] - at[a][1]]);
            let near = with_ring(&line_cells[index]);
            let (hw, hh) = (w / 2.0 + half, h / 2.0 + half);
            let mut taken: Vec<(f64, f64)> = Vec::new();
            let mut what: Vec<(bool, usize)> = Vec::new(); // (a line, which)
            for other in filed(&line_grid, &near).into_iter().filter(|other| *other != index) {
                if let Some(span) = geos[other].room_interval(pa, d, w / 2.0, h / 2.0) {
                    taken.push(span);
                    what.push((true, other));
                }
            }
            for other in filed(&grid.cells, &near) {
                if let Some(span) = box_interval(pa, d, &grid.boxes[other], hw, hh) {
                    taken.push(span);
                    what.push((false, other));
                }
            }
            let (t, in_way) = choose_spot(&taken, 1.0 / length.max(1.0), spots[index]);
            let c = [pa[0] + d[0] * t, pa[1] + d[1] * t];
            let mine = around(c, hw, hh);
            grid.add(mine);
            owners.push(Owner::Label(index));
            look.spots[index] = Some(t);
            for (is_line, other) in in_way.into_iter().map(|i| what[i]) {
                if is_line {
                    self.part_lines(&mut look, at, index, other, c, (w, h), turn);
                } else {
                    self.part_boxes(&mut look, at, Owner::Label(index), &mine, owners[other], &grid.boxes[other]);
                }
            }
        }
        if let Some(pinned) = self.pinned {
            look.moves[pinned] = [0.0, 0.0];
            for problem in &mut look.report {
                problem.moves.retain(|(node, ..)| *node != pinned);
            }
        }
        look
    }

    /// Two boxes that overlap: moves that take them apart.
    fn part_boxes(&self, look: &mut Look, at: &[Point], first: Owner, rect: &Rect, second: Owner, other: &Rect) {
        let dx = (other[0] + other[2] - rect[0] - rect[2]) / 2.0;
        let dy = (other[1] + other[3] - rect[1] - rect[3]) / 2.0;
        let pen_x = (rect[2] - rect[0] + other[2] - other[0]) / 2.0 - dx.abs();
        let pen_y = (rect[3] - rect[1] + other[3] - other[1]) / 2.0 - dy.abs();
        // how far the second must move away from the first to clear it, and a pixel more
        let (pen, vx, vy) = if pen_x < pen_y {
            let pen = pen_x + 1.0;
            (pen, if dx >= 0.0 { pen } else { -pen }, 0.0)
        } else {
            let pen = pen_y + 1.0;
            (pen, 0.0, if dy >= 0.0 { pen } else { -pen })
        };
        let need = ((pen_x + dx.abs()) / dx.abs().max(1e-9)).min((pen_y + dy.abs()) / dy.abs().max(1e-9));
        let ends = |owner: Owner| match owner {
            Owner::Name(node) => vec![node],
            Owner::Label(index) => vec![self.g.edges[index].0, self.g.edges[index].1],
        };
        let (mine, theirs) = (ends(first), ends(second));
        let names: Vec<usize> = mine.iter().chain(&theirs).copied().collect();
        let away = |to: usize, from: usize| unit(at[to][0] - at[from][0], at[to][1] - at[from][1]);
        let moves = match (mine[..].len(), second) {
            (1, _) => vec![(mine[0], -vx / 2.0, -vy / 2.0), (theirs[0], vx / 2.0, vy / 2.0)],
            (_, Owner::Name(name)) if mine.contains(&name) => {
                // a label and its own end: lengthen the line
                let far = if mine[0] == name { mine[1] } else { mine[0] };
                let [x, y] = away(name, far);
                vec![(far, -x * pen / 2.0, -y * pen / 2.0), (name, x * pen / 2.0, y * pen / 2.0)]
            }
            (_, Owner::Name(name)) => {
                vec![(name, vx / 2.0, vy / 2.0), (mine[0], -vx / 2.0, -vy / 2.0), (mine[1], -vx / 2.0, -vy / 2.0)]
            }
            (_, Owner::Label(_)) => match shared_end(&mine, &theirs) {
                Some(hub) => [(&mine, -1.0), (&theirs, 1.0)]
                    .into_iter()
                    .map(|(edge, sign)| {
                        let far = if edge[0] == hub { edge[1] } else { edge[0] };
                        let [x, y] = away(far, hub);
                        (far, x * pen / 2.0 + sign * vx / 2.0, y * pen / 2.0 + sign * vy / 2.0)
                    })
                    .collect(),
                None => {
                    let push = |nodes: &[usize], x: f64, y: f64| nodes.iter().map(|n| (*n, x, y)).collect::<Vec<_>>();
                    let mut moves = push(&mine, -vx / 2.0, -vy / 2.0);
                    moves.extend(push(&theirs, vx / 2.0, vy / 2.0));
                    moves
                }
            },
        };
        // growing the picture parts two boxes whose centres differ
        look.settle(need, &names, moves, dx.abs() <= 0.5 && dy.abs() <= 0.5);
    }

    /// The label of line `index` (centred on `c`) in the way of the line `other`.
    #[allow(clippy::too_many_arguments)]
    fn part_lines(&self, look: &mut Look, at: &[Point], index: usize, other: usize, c: Point, size: Size, turn: bool) {
        let g = self.g;
        let ((a, b), (oa, ob)) = (g.edges[index], g.edges[other]);
        let away = away_from_line(c, at[oa], at[ob], size.0 / 2.0, size.1 / 2.0);
        let Away { x, y, short, distance: far_off, .. } = away;
        let need = (short + far_off) / far_off.max(1e-9);
        let Some(hub) = shared_end(&[a, b], &[oa, ob]) else {
            // the label's line and the other line step apart (the label's line all the way when the label
            // sits on the other line: growing never parts them)
            let stuck = far_off <= STUCK * (short + far_off);
            let moves = if stuck {
                vec![(a, x * short, y * short), (b, x * short, y * short)]
            } else {
                let (mx, my) = (x * short / 2.0, y * short / 2.0);
                vec![(a, mx, my), (b, mx, my), (oa, -x * short / 2.0, -y * short / 2.0), (ob, -x * short / 2.0, -y * short / 2.0)]
            };
            return look.settle(need, &[a, b, oa, ob], moves, stuck);
        };
        // two lines from one name: turn them apart and lengthen the label's line, so the label moves out
        // to where the two lines are far enough apart
        let far = if a == hub { b } else { a };
        let far_other = if oa == hub { ob } else { oa };
        let (ph, pf, po) = (at[hub], at[far], at[far_other]);
        let [ex, ey] = unit(pf[0] - ph[0], pf[1] - ph[1]);
        let [fx, fy] = unit(po[0] - ph[0], po[1] - ph[1]);
        let side = ex * fy - ey * fx;
        let sine = side.abs();
        let along = (distance(c, ph) / distance(pf, ph).max(1e-9)).max(0.2);
        if sine <= STUCK || need > if turn { TURN_NEED } else { BIG } {
            // (almost) the same direction: the end with fewer lines turns away round the shared name
            let mut mover = if g.lines[far].len() <= g.lines[far_other].len() { far } else { far_other };
            if Some(mover) == self.pinned {
                mover = if mover == far { far_other } else { far };
            }
            let pm = at[mover];
            let turn = if (side >= 0.0) == (mover == far_other) { STUCK_TURN } else { -STUCK_TURN };
            let (vx, vy) = (pm[0] - ph[0], pm[1] - ph[1]);
            let (cos, sin) = (turn.cos(), turn.sin());
            let to = [ph[0] + vx * cos - vy * sin - pm[0], ph[1] + vx * sin + vy * cos - pm[1]];
            return look.settle(need, &[far, far_other, hub], vec![(mover, to[0], to[1])], true);
        }
        let grow = short / sine.max(0.25) / (2.0 * along);
        let moves = vec![
            (far, x * short / (2.0 * along) + ex * grow, y * short / (2.0 * along) + ey * grow),
            (far_other, -x * short / 2.0, -y * short / 2.0),
        ];
        look.settle(need, &[far, far_other, hub], moves, false);
    }

    /// `_grow_and_shrink`: until nothing is in the way; then shrunk back as far as it stays clear.
    fn grow_and_shrink(&mut self, mut at: Vec<Point>, mut spots: Spots, start: &[Point]) -> (Vec<Point>, Spots) {
        let mut grown = 0;
        let mut tries = 0;
        let mut before: Option<(Look, Vec<Point>)> = None; // before names were moved one by one
        let mut look = Look { report: Vec::new(), moves: Vec::new(), spots: Vec::new() };
        for _ in 0..3 * GROW_ROUNDS {
            look = self.look(&at, &spots, false);
            spots.clone_from(&look.spots);
            if look.found() == 0 || grown >= GROW_ROUNDS {
                break;
            }
            if let Some((old, old_at)) = before.take() {
                if look.found() < old.found() {
                    tries = 0;
                } else {
                    // moving them did not help: back to before, and grow
                    (look, at) = (old, old_at);
                    spots.clone_from(&look.spots);
                    tries = RELOCATE_TRIES;
                }
            }
            // problems that growing would take long to clear (or a few left): one of their names moves to a
            // nearby spot where less is in the way
            let few = look.found() <= RELOCATE_MAX;
            let outlier = HARD_NEED.max(HARD_NEED * look.middle_need());
            let hard: Vec<&Problem> = look.worst_first().into_iter().filter(|p| p.need > outlier || few).collect();
            if tries < RELOCATE_TRIES && !hard.is_empty() {
                tries += 1;
                let old = at.clone();
                // while many are left a third of the budget is kept for the last few, where it helps most
                if (few || self.budget >= RELOCATE_BUDGET * 2 / 3) && self.relocate(&mut at, &spots, &hard) {
                    before = Some((look.clone(), old));
                    continue;
                }
            }
            // then more room where the problems are, kept only when fewer are left
            if few {
                let local = self.grow_locally(&at, &spots, &look).or_else(|| self.nudge(&at, &spots, &look));
                if let Some(local) = local {
                    (at, spots) = local;
                    tries = 0;
                    continue;
                }
                look = self.look(&at, &spots, true);
                spots.clone_from(&look.spots);
            }
            step(&mut at, &look);
            scale_up(&mut at, look.growth());
            grown += 1;
            tries = 0;
        }
        if look.found() > 0 {
            for _ in 0..GROW_ROUNDS {
                // the guarantee: growing alone (with the moves for what growing cannot fix)
                step(&mut at, &look);
                scale_up(&mut at, GROW_MAX);
                look = self.look(&at, &spots, true);
                spots.clone_from(&look.spots);
                if look.found() == 0 {
                    break;
                }
            }
        }
        let widest = |(w, h): Size| w.max(h);
        let (size, smallest) = (widest(span(&at)), widest(span(start)));
        if look.found() > 0 || size <= smallest * 1.001 {
            return (at, spots);
        }
        let (mut low, mut high) = (smallest / size, 1.0);
        let mut best = (at.clone(), spots.clone());
        for _ in 0..SHRINK_STEPS {
            let factor = (low + high) / 2.0;
            let mut trial = at.clone();
            scale_up(&mut trial, factor);
            let look = self.look(&trial, &spots, false);
            if look.found() > 0 {
                low = factor;
            } else {
                high = factor;
                best = (trial, look.spots);
            }
        }
        best
    }

    /// Room round the worst problem instead of the whole picture: inside a circle round its names everything
    /// grows, outside it everything moves out by as much as the circle grew.
    fn grow_locally(&mut self, at: &[Point], spots: &Spots, look: &Look) -> Option<(Vec<Point>, Spots)> {
        let worst = look.worst_first()[0];
        let points: Vec<Point> = unique(&worst.names).iter().map(|node| at[*node]).collect();
        let count = points.len() as f64;
        let c = [sum(points.iter().map(|p| p[0])) / count, sum(points.iter().map(|p| p[1])) / count];
        let (w, h) = span(at);
        let radius = (high(points.iter().map(|p| distance(*p, c))) * 1.25).min(0.2 * w.max(h)) + 1.0;
        let factor = worst.need.max(GROW).min(GROW_MAX);
        let grown = |p: &Point| {
            let r = distance(*p, c);
            let to = if r <= radius { r * factor } else { r + (factor - 1.0) * radius };
            let scale = if r > 1e-9 { to / r } else { 1.0 };
            [c[0] + (p[0] - c[0]) * scale, c[1] + (p[1] - c[1]) * scale]
        };
        let trial: Vec<Point> = at.iter().map(grown).collect();
        let after = self.look(&trial, spots, false);
        (after.found() < look.found()).then_some((trial, after.spots))
    }

    /// The moves the problems ask for, all at once, once and twice as far.
    fn nudge(&mut self, at: &[Point], spots: &Spots, look: &Look) -> Option<(Vec<Point>, Spots)> {
        for factor in [1.0, 2.0] {
            let mut trial = at.to_vec();
            for (node, dx, dy) in look.report.iter().flat_map(|p| &p.moves) {
                trial[*node][0] += dx * factor;
                trial[*node][1] += dy * factor;
            }
            let after = self.look(&trial, spots, false);
            if after.found() < look.found() {
                return Some((trial, after.spots));
            }
        }
        None
    }

    /// `_relocate`: for each problem, its names (fewest lines first) are tried on spots round where they are;
    /// the spot with the fewest things in the way is kept. True when a name moved.
    fn relocate(&mut self, at: &mut [Point], spots: &Spots, report: &[&Problem]) -> bool {
        if self.budget == 0 {
            return false;
        }
        let g = self.g;
        let mut moved = false;
        let mut state = self.filed_state(at, spots);
        let mut tried: HashSet<usize> = self.pinned.into_iter().collect();
        let (x0, x1, y0, y1) = limits(at);
        let ring: Vec<Point> = (0..8).map(|i| TURN * f64::from(i) / 8.0).map(|a| [a.cos(), a.sin()]).collect();
        let turns = [8.0_f64, -8.0, 20.0, -20.0].map(|degrees| [degrees.to_radians().cos(), degrees.to_radians().sin()]);
        for problem in report {
            let names = unique(&problem.names);
            let mut order = names.clone();
            order.sort_by_key(|node| g.lines[*node].len());
            for node in order {
                if tried.contains(&node) || g.lines[node].len() > RELOCATE_MAX_LINES || tried.len() >= RELOCATE_NAMES {
                    continue;
                }
                tried.insert(node);
                let [x, y] = at[node];
                let current = self.cost(at, &state, node, [x, y], usize::MAX);
                if current == 0 {
                    continue;
                }
                // the way the problem pushes it; turned round the other names of the problem, or further
                // from them; nearby spots
                let pushed = problem.moves.iter().filter(|(n, dx, dy)| *n == node && (*dx != 0.0 || *dy != 0.0));
                let mut groups: Vec<Vec<Point>> = vec![pushed.map(|(_, dx, dy)| [x + dx, y + dy]).collect()];
                for [ox, oy] in names.iter().filter(|other| **other != node).map(|other| at[*other]) {
                    let (vx, vy) = (x - ox, y - oy);
                    let turned = turns.iter().map(|[c, s]| [ox + vx * c - vy * s, oy + vx * s + vy * c]);
                    groups.push(turned.chain([[ox + vx * 1.35, oy + vy * 1.35]]).collect());
                }
                for radius in [1.0, 2.5] {
                    groups.push(ring.iter().map(|u| [x + u[0] * radius * self.cell, y + u[1] * radius * self.cell]).collect());
                }
                let mut best: Option<(usize, Point)> = None;
                for group in groups {
                    for spot in group {
                        if spot[0] < x0 || spot[0] > x1 || spot[1] < y0 || spot[1] > y1 {
                            continue; // inside the picture as it is: a move never stretches it
                        }
                        if self.budget == 0 {
                            break;
                        }
                        self.budget -= 1;
                        let limit = best.map_or(current, |b| b.0);
                        let value = self.cost(at, &state, node, spot, limit);
                        if value < limit {
                            best = Some((value, spot));
                        }
                    }
                    if best.is_some_and(|b| b.0 == 0) {
                        break;
                    }
                }
                if let Some((_, spot)) = best {
                    at[node] = spot;
                    moved = true;
                    state = self.filed_state(at, spots);
                    break;
                }
            }
        }
        moved
    }

    fn filed_state(&mut self, at: &[Point], spots: &Spots) -> Filed {
        let g = self.g;
        let half = ROOM_GAP / 2.0;
        let mut state = Filed {
            lines: Grid::new(),
            geos: Vec::with_capacity(g.edges.len()),
            names: BoxGrid::new(self.cell),
            labels: BoxGrid::new(self.cell),
            label_of: Vec::new(),
        };
        for index in 0..g.edges.len() {
            let seen = self.line(index, at);
            for cell in &seen.cells {
                state.lines.entry(*cell).or_default().push(index);
            }
            state.geos.push(seen.line);
        }
        for (node, size) in g.sizes.iter().enumerate() {
            state.names.add(rect(at[node], *size, half));
        }
        for (index, (a, b)) in g.edges.iter().enumerate() {
            if let (Some(size), Some(t)) = (g.labels[index], spots[index]) {
                state.labels.add(rect(along(at[*a], at[*b], t), size, half));
                state.label_of.push(index);
            }
        }
        state
    }

    /// What is in the way of `node` at `p`: its box, its lines and their labels; counting stops at `limit`.
    fn cost(&self, at: &[Point], state: &Filed, node: usize, p: Point, limit: usize) -> usize {
        let g = self.g;
        let half = ROOM_GAP / 2.0;
        let own = |index: usize| g.edges[index].0 == node || g.edges[index].1 == node;
        let (w, h) = g.sizes[node];
        let mine = rect(p, (w, h), half);
        let mut total = state.names.hits(&mine).into_iter().filter(|i| *i != node).count();
        total += state.labels.hits(&mine).into_iter().filter(|i| !own(state.label_of[*i])).count();
        if total >= limit {
            return total;
        }
        let near = filed(&state.lines, &self.cells_near(p, w.max(h) / 2.0 + LINE_CLEARANCE));
        let hit = |i: &usize| !own(*i) && self.name_lines[*i] && state.geos[*i].near(p, w / 2.0, h / 2.0);
        total += near.iter().filter(|i| hit(i)).count();
        let mut lines: Vec<(f64, usize, usize, Line)> =
            g.lines[node].iter().map(|(i, other)| (distance(at[*other], p), *i, *other, Line::new(p, at[*other]))).collect();
        lines.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut new_boxes = vec![mine];
        for (length, index, other, line) in &lines {
            if total >= limit {
                return total;
            }
            let q = at[*other];
            let cells = with_ring(&cells_along(p, q, self.cell));
            let near_names = filed(&state.names.cells, &cells);
            let mut near_labels = filed(&state.labels.cells, &cells);
            near_labels.retain(|i| !own(state.label_of[*i]));
            if self.name_lines[*index] {
                let hit = |i: &usize| {
                    let (tw, th) = g.sizes[*i];
                    i != &node && i != other && line.near(at[*i], tw / 2.0, th / 2.0)
                };
                total += near_names.iter().filter(|i| hit(i)).count();
            }
            total += near_labels.iter().filter(|i| near_rect(line, &state.labels.boxes[**i])).count();
            let Some((lw, lh)) = g.labels[*index] else { continue };
            let (hw, hh) = (lw / 2.0 + half, lh / 2.0 + half);
            let d = [q[0] - p[0], q[1] - p[1]];
            let others = filed(&state.lines, &cells).into_iter().filter(|i| !own(*i)).map(|i| state.geos[i]);
            let siblings = lines.iter().filter(|(_, i, ..)| i != index).map(|(.., line)| *line);
            let mut taken: Vec<(f64, f64)> =
                others.chain(siblings).filter_map(|line| line.room_interval(p, d, lw / 2.0, lh / 2.0)).collect();
            let boxes = near_names.iter().filter(|i| **i != node).map(|i| &state.names.boxes[*i]);
            let boxes = boxes.chain(near_labels.iter().map(|i| &state.labels.boxes[*i])).chain(&new_boxes);
            taken.extend(boxes.filter_map(|other| box_interval(p, d, other, hw, hh)));
            let (t, in_way) = choose_spot(&taken, 1.0 / length.max(1.0), None);
            total += in_way.len();
            new_boxes.push(around([p[0] + d[0] * t, p[1] + d[1] * t], hw, hh));
        }
        total
    }
}

/// Everything placed, filed by grid cells.
struct Filed {
    lines: Grid,
    geos: Vec<Line>,
    names: BoxGrid,
    labels: BoxGrid,
    label_of: Vec<usize>,
}

/// A placed label (its box holds half the gap round it) within the clearance of the line.
pub fn near_rect(line: &Line, label: &Rect) -> bool {
    let half = ROOM_GAP / 2.0;
    let middle = [(label[0] + label[2]) / 2.0, (label[1] + label[3]) / 2.0];
    line.near(middle, (label[2] - label[0]) / 2.0 - half, (label[3] - label[1]) / 2.0 - half)
}

fn step(at: &mut [Point], look: &Look) {
    for (p, [dx, dy]) in at.iter_mut().zip(&look.moves) {
        *p = [p[0] + dx, p[1] + dy];
    }
}

/// The one name both lines end at.
fn shared_end(first: &[usize], second: &[usize]) -> Option<usize> {
    let mut shared = first.iter().filter(|node| second.contains(node));
    let hub = shared.next()?;
    shared.next().is_none().then_some(*hub)
}

fn unique(names: &[usize]) -> Vec<usize> {
    let mut seen = Vec::new();
    for name in names {
        if !seen.contains(name) {
            seen.push(*name);
        }
    }
    seen
}
