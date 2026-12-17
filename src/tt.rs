use crate::game::SearchKey;

pub const TT_WAYS: usize = 4;
pub const INVALID_NODE_ID: u32 = u32::MAX;
pub const INVALID_POLICY_SLOT: u32 = u32::MAX;
pub const MAX_POLICY_VALUES: usize = 0x00FF_FFFF;
const POLICY_OFFSET_MASK: u32 = 0x00FF_FFFF;
const POLICY_LEN_SHIFT: u32 = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InsertResult {
    InsertedEmpty,
    UpdatedExisting,
    Replaced,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TtEntry {
    pub search_hash: u64,
    pub key: SearchKey,
    pub node_id: u32,
    pub generation: u16,
    pub priority: u16,
}

impl TtEntry {
    pub const EMPTY: Self = Self {
        search_hash: 0,
        key: SearchKey::EMPTY,
        node_id: INVALID_NODE_ID,
        generation: 0,
        priority: 0,
    };

    #[inline(always)]
    pub const fn is_empty(self) -> bool {
        self.node_id == INVALID_NODE_ID
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct TtBucket {
    pub entries: [TtEntry; TT_WAYS],
}

impl TtBucket {
    pub const EMPTY: Self = Self {
        entries: [TtEntry::EMPTY; TT_WAYS],
    };
}

/// Four-way set-associative MCTS transposition table over caller-owned buckets.
///
/// No allocation occurs here. The application decides where the backing array
/// lives (static memory, arena, Boxed array, mmap, etc.).
pub struct TranspositionTable<'a> {
    buckets: &'a mut [TtBucket],
    mask: usize,
    generation: u16,
}

impl<'a> TranspositionTable<'a> {
    pub fn new(buckets: &'a mut [TtBucket]) -> Self {
        assert!(!buckets.is_empty(), "TT needs at least one bucket");
        assert!(buckets.len().is_power_of_two(), "TT bucket count must be a power of two");
        Self {
            mask: buckets.len() - 1,
            buckets,
            generation: 1,
        }
    }

    #[inline(always)]
    pub const fn generation(&self) -> u16 {
        self.generation
    }

    /// Lazily invalidate every existing TT entry without clearing the backing
    /// buckets. Entries are valid only in the current generation. A physical
    /// clear is required only once per 65,535 graph resets when the u16 epoch
    /// would wrap and could otherwise make ancient entries look current again.
    #[inline]
    pub fn next_generation(&mut self) {
        if self.generation == u16::MAX {
            self.clear();
            self.generation = 1;
        } else {
            self.generation += 1;
        }
    }

    pub fn clear(&mut self) {
        let mut i = 0usize;
        while i < self.buckets.len() {
            self.buckets[i] = TtBucket::EMPTY;
            i += 1;
        }
    }

    #[inline(always)]
    fn bucket_index(&self, search_hash: u64) -> usize {
        search_hash as usize & self.mask
    }

    #[inline]
    pub fn find(&self, search_hash: u64, key: SearchKey) -> Option<u32> {
        let bucket = &self.buckets[self.bucket_index(search_hash)];
        let mut i = 0usize;
        while i < TT_WAYS {
            let entry = bucket.entries[i];
            if !entry.is_empty()
                && entry.generation == self.generation
                && entry.search_hash == search_hash
                && entry.key == key
            {
                return Some(entry.node_id);
            }
            i += 1;
        }
        None
    }

    /// Mutable probe used by active search. A hit is refreshed into the current
    /// generation so hot transpositions are not selected as stale victims.
    #[inline]
    pub fn find_and_touch(
        &mut self,
        search_hash: u64,
        key: SearchKey,
        priority: u16,
    ) -> Option<u32> {
        let idx = self.bucket_index(search_hash);
        let generation = self.generation;
        let bucket = &mut self.buckets[idx];
        let mut i = 0usize;
        while i < TT_WAYS {
            let entry = bucket.entries[i];
            if !entry.is_empty()
                && entry.generation == generation
                && entry.search_hash == search_hash
                && entry.key == key
            {
                if priority > bucket.entries[i].priority {
                    bucket.entries[i].priority = priority;
                }
                return Some(entry.node_id);
            }
            i += 1;
        }
        None
    }

    /// Insert/update a node. Entries from an older graph generation are
    /// immediately reusable as empty ways. Replacement order inside the
    /// current graph is exact match -> empty/stale way -> lowest priority.
    #[inline]
    pub fn insert(
        &mut self,
        search_hash: u64,
        key: SearchKey,
        node_id: u32,
        priority: u16,
    ) -> InsertResult {
        debug_assert!(node_id != INVALID_NODE_ID);
        let idx = self.bucket_index(search_hash);
        let generation = self.generation;
        let bucket = &mut self.buckets[idx];

        let mut i = 0usize;
        while i < TT_WAYS {
            let entry = bucket.entries[i];
            if !entry.is_empty()
                && entry.generation == generation
                && entry.search_hash == search_hash
                && entry.key == key
            {
                bucket.entries[i].node_id = node_id;
                bucket.entries[i].priority = priority;
                return InsertResult::UpdatedExisting;
            }
            i += 1;
        }

        i = 0;
        while i < TT_WAYS {
            if bucket.entries[i].is_empty() || bucket.entries[i].generation != generation {
                bucket.entries[i] = TtEntry {
                    search_hash,
                    key,
                    node_id,
                    generation,
                    priority,
                };
                return InsertResult::InsertedEmpty;
            }
            i += 1;
        }

        let mut victim = 0usize;
        let mut victim_priority = bucket.entries[0].priority;
        i = 1;
        while i < TT_WAYS {
            let p = bucket.entries[i].priority;
            if p < victim_priority {
                victim = i;
                victim_priority = p;
            }
            i += 1;
        }

        bucket.entries[victim] = TtEntry {
            search_hash,
            key,
            node_id,
            generation,
            priority,
        };
        InsertResult::Replaced
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct EvaluationPayload {
    pub win: f32,
    pub draw: f32,
    pub loss: f32,
    /// Packed handle into the fixed policy arena. No policy vector is stored here.
    pub policy_slot: u32,
}

impl EvaluationPayload {
    pub const EMPTY: Self = Self {
        win: 0.0,
        draw: 0.0,
        loss: 0.0,
        policy_slot: INVALID_POLICY_SLOT,
    };

    /// `policy_slot` packs a 24-bit start offset and an 8-bit `(len - 1)`.
    /// Legal move count is at most 256, so no extra payload bytes are needed.
    #[inline(always)]
    pub const fn policy_start(self) -> Option<usize> {
        if self.policy_slot == INVALID_POLICY_SLOT {
            None
        } else {
            Some((self.policy_slot & POLICY_OFFSET_MASK) as usize)
        }
    }

    #[inline(always)]
    pub const fn policy_len(self) -> usize {
        if self.policy_slot == INVALID_POLICY_SLOT {
            0
        } else {
            (((self.policy_slot >> POLICY_LEN_SHIFT) & 0xFF) + 1) as usize
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyArenaError {
    CapacityExceeded,
    TooManyMoves,
}

/// Fixed monotonic arena of policy priors. The evaluation cache stores a packed
/// 32-bit handle into this array; no Vec or per-evaluation allocation exists.
pub struct PolicyArena<'a> {
    values: &'a mut [f32],
    next: usize,
}

impl<'a> PolicyArena<'a> {
    pub fn new(values: &'a mut [f32]) -> Self {
        assert!(values.len() <= MAX_POLICY_VALUES, "policy arena exceeds 24-bit handle space");
        Self { values, next: 0 }
    }

    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.next
    }

    #[inline(always)]
    pub const fn capacity(&self) -> usize {
        self.values.len()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.next = 0;
    }

    #[inline]
    pub fn alloc_copy(&mut self, priors: &[f32]) -> Result<u32, PolicyArenaError> {
        let len = priors.len();
        if len == 0 || len > 256 {
            return Err(PolicyArenaError::TooManyMoves);
        }
        if self.next + len > self.values.len() || self.next + len > MAX_POLICY_VALUES {
            return Err(PolicyArenaError::CapacityExceeded);
        }
        let start = self.next;
        self.values[start..start + len].copy_from_slice(priors);
        self.next += len;
        let handle = (((len as u32 - 1) & 0xFF) << POLICY_LEN_SHIFT) | start as u32;
        debug_assert!(handle != INVALID_POLICY_SLOT);
        Ok(handle)
    }

    #[inline(always)]
    pub fn get(&self, handle: u32) -> Option<&[f32]> {
        if handle == INVALID_POLICY_SLOT {
            return None;
        }
        let start = (handle & POLICY_OFFSET_MASK) as usize;
        let len = (((handle >> POLICY_LEN_SHIFT) & 0xFF) + 1) as usize;
        let end = start.checked_add(len)?;
        if end > self.next {
            return None;
        }
        Some(&self.values[start..end])
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct EvalEntry {
    pub search_hash: u64,
    pub key: SearchKey,
    pub eval: EvaluationPayload,
    pub generation: u16,
    occupied: u16,
}

impl EvalEntry {
    pub const EMPTY: Self = Self {
        search_hash: 0,
        key: SearchKey::EMPTY,
        eval: EvaluationPayload::EMPTY,
        generation: 0,
        occupied: 0,
    };

    #[inline(always)]
    const fn is_empty(self) -> bool {
        self.occupied == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct EvalBucket {
    pub entries: [EvalEntry; TT_WAYS],
}

impl EvalBucket {
    pub const EMPTY: Self = Self {
        entries: [EvalEntry::EMPTY; TT_WAYS],
    };
}

/// Fixed, four-way cache for neural-network evaluations.
///
/// It intentionally stores only W/D/L plus a fixed-arena policy handle. The
/// potentially large policy array is not duplicated inside every hash bucket.
pub struct EvaluationCache<'a> {
    buckets: &'a mut [EvalBucket],
    mask: usize,
    generation: u16,
}

impl<'a> EvaluationCache<'a> {
    pub fn new(buckets: &'a mut [EvalBucket]) -> Self {
        assert!(!buckets.is_empty(), "evaluation cache needs at least one bucket");
        assert!(buckets.len().is_power_of_two(), "evaluation cache bucket count must be a power of two");
        Self {
            mask: buckets.len() - 1,
            buckets,
            generation: 1,
        }
    }

    #[inline(always)]
    fn bucket_index(&self, search_hash: u64) -> usize {
        search_hash as usize & self.mask
    }

    #[inline]
    pub fn find(&self, search_hash: u64, key: SearchKey) -> Option<EvaluationPayload> {
        let bucket = &self.buckets[self.bucket_index(search_hash)];
        let mut i = 0usize;
        while i < TT_WAYS {
            let entry = bucket.entries[i];
            if !entry.is_empty() && entry.search_hash == search_hash && entry.key == key {
                return Some(entry.eval);
            }
            i += 1;
        }
        None
    }

    /// Search-time probe that refreshes a hit into the current generation.
    #[inline]
    pub fn find_and_touch(
        &mut self,
        search_hash: u64,
        key: SearchKey,
    ) -> Option<EvaluationPayload> {
        let idx = self.bucket_index(search_hash);
        let generation = self.generation;
        let bucket = &mut self.buckets[idx];
        let mut i = 0usize;
        while i < TT_WAYS {
            let entry = bucket.entries[i];
            if !entry.is_empty() && entry.search_hash == search_hash && entry.key == key {
                bucket.entries[i].generation = generation;
                return Some(entry.eval);
            }
            i += 1;
        }
        None
    }

    #[inline]
    pub fn insert(&mut self, search_hash: u64, key: SearchKey, eval: EvaluationPayload) -> InsertResult {
        let idx = self.bucket_index(search_hash);
        let generation = self.generation;
        let bucket = &mut self.buckets[idx];

        let mut i = 0usize;
        while i < TT_WAYS {
            let e = bucket.entries[i];
            if !e.is_empty() && e.search_hash == search_hash && e.key == key {
                bucket.entries[i].eval = eval;
                bucket.entries[i].generation = generation;
                return InsertResult::UpdatedExisting;
            }
            i += 1;
        }

        i = 0;
        while i < TT_WAYS {
            if bucket.entries[i].is_empty() {
                bucket.entries[i] = EvalEntry {
                    search_hash,
                    key,
                    eval,
                    generation,
                    occupied: 1,
                };
                return InsertResult::InsertedEmpty;
            }
            i += 1;
        }

        let mut victim = 0usize;
        let mut victim_age = generation.wrapping_sub(bucket.entries[0].generation);
        i = 1;
        while i < TT_WAYS {
            let age = generation.wrapping_sub(bucket.entries[i].generation);
            if age > victim_age {
                victim = i;
                victim_age = age;
            }
            i += 1;
        }

        bucket.entries[victim] = EvalEntry {
            search_hash,
            key,
            eval,
            generation,
            occupied: 1,
        };
        InsertResult::Replaced
    }

    #[inline]
    pub fn next_generation(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.generation = 1;
        }
    }

    pub fn clear(&mut self) {
        let mut i = 0usize;
        while i < self.buckets.len() {
            self.buckets[i] = EvalBucket::EMPTY;
            i += 1;
        }
    }
}
