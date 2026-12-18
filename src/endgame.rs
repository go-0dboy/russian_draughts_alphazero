//! Bounded proof search for the five-move exception. No heuristic WDL labels.
use crate::{generate_moves, Adjudicator, CacheEpoch, EndgameAdjudication, Game, GameResult,
            GameStatus, Move, SearchOutcome, DEFAULT_MOVE_BUFFER_CAPACITY};

const ROAD: EndgameAdjudication = EndgameAdjudication::LoneKingOnBigRoadFiveMoveRule;
const UNKNOWN: (i8, i8) = (-1, 1);

#[derive(Default)]
pub struct RoadArbiter {
    pub cutoffs: u64,
    pub proved: u64,
    pub nodes: u64,
}

impl Adjudicator for RoadArbiter {
    fn cache_epoch(&self) -> CacheEpoch {
        CacheEpoch::new(0x524f_4144_5052_4f46, 1)
    }

    fn use_neural_leaf(&mut self, reason: EndgameAdjudication) -> bool {
        if reason != ROAD { return false; }
        self.cutoffs += 1;
        true
    }

    fn adjudicate(&mut self, game: &Game, reason: EndgameAdjudication) -> Option<SearchOutcome> {
        if reason != ROAD || game.status() != GameStatus::NeedsAdjudication(ROAD) {
            return None;
        }
        let mut left = 100_000;
        // Prove short tactics before a single deep alternative consumes the budget.
        let mut copy = game.clone();
        let mut bounds = UNKNOWN;
        for depth in 1..=24 {
            let (a, b) = solve(&mut copy, depth, &mut left);
            bounds = (bounds.0.max(a), bounds.1.min(b));
            if bounds.0 == bounds.1 || left == 0 { break; }
        }
        self.nodes += 100_000 - left;
        let result = match bounds {
            (1, 1) => SearchOutcome::Win,
            (-1, -1) => SearchOutcome::Loss,
            (0, 0) => SearchOutcome::Draw,
            _ => return None,
        };
        self.proved += 1;
        Some(result)
    }
}

// Negamax over value intervals. Re-evaluating the road condition would recurse
// into the arbiter itself. Play through it to test for a forced win, preserving
// the actual position history, automatic draws and optional draw claims.
fn solve(game: &mut Game, depth: u8, left: &mut u64) -> (i8, i8) {
    if *left == 0 { return UNKNOWN; }
    *left -= 1;
    let mut moves = [Move::EMPTY; DEFAULT_MOVE_BUFFER_CAPACITY];
    let n = generate_moves(game.position(), &mut moves);
    match game.status_with_legal_count(n) {
        GameStatus::Finished(GameResult::Win(side)) => {
            let v = if side == game.position().side_to_move { 1 } else { -1 };
            return (v, v);
        }
        GameStatus::Finished(GameResult::Draw(_)) => return (0, 0),
        GameStatus::NeedsAdjudication(reason) if reason != ROAD => return UNKNOWN,
        _ => {}
    }
    let claim = game.threefold_claim_available()
        || moves[..n].iter().any(|&m| game.move_creates_third_repetition(m));
    let mut low = if claim { 0 } else { -1 };
    let mut high = low;
    if depth == 0 || game.history().remaining_capacity() == 0 { return (low, 1); }
    for &mv in &moves[..n] {
        if *left == 0 { return (low, 1); }
        let undo = game.play_with_undo(mv);
        let (a, b) = solve(game, depth - 1, left);
        game.undo(undo);
        low = low.max(-b);
        high = high.max(-a);
        if low == 1 { break; }
    }
    (low, high)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Position, Side};

    #[test]
    fn budget_cannot_turn_unknown_into_draw() {
        let mut game = Game::initial();
        let key = game.search_key();
        assert_eq!(solve(&mut game, 24, &mut 1), UNKNOWN);
        assert_eq!(solve(&mut game, 0, &mut 50), UNKNOWN);
        assert_eq!(key, game.search_key());
        assert_eq!(RoadArbiter::default().adjudicate(&game, ROAD), None);
    }

    #[test]
    fn forced_loss_requires_all_replies() {
        // White a1 can only move to b2, where black c3 captures it.
        let mut game = Game::new(Position { white: 1, black: 1<<9, kings: 0,
                                            side_to_move: Side::White });
        assert_eq!(solve(&mut game, 1, &mut 50), UNKNOWN);
        assert_eq!(solve(&mut game, 2, &mut 50), (-1,-1));
    }
}
