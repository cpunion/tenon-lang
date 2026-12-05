/* Verified Taut Playground Presets spanning all orthogonal language pillars. */
window.TAUT_PRESETS = [
  {
    id: "refinements",
    title: "Refinements & L0 Proofs",
    pillar: "Refinements",
    defaultAction: "run",
    description: "Subtype predicates proved instantaneously in L0 with zero Z3 spawn. Change 42 to 120 to trigger compile-time E0410.",
    source: `// Pillar 1: Refinement Types & L0 Fast-Path Verification
// Try changing \`remaining(42)\` to \`remaining(120)\` and click Check!

pub type Percent = Int where 0 <= self && self <= 100

pub pure fn clamp_percent(x Int) Percent {
    if x < 0 { 0 } else if x > 100 { 100 } else { x }
}

pub pure fn remaining(used Percent) Percent {
    100 - used
}

pub fn main() Int {
    let used Percent = clamp_percent(42)
    let left Percent = remaining(used)
    print(left)
    left
}
`
  },
  {
    id: "date-record",
    title: "Dependent Date Record",
    pillar: "Refinements",
    defaultAction: "check",
    description: "Dependent record fields (`day <= days_in_month(year, month)`) + parity algebra (`Odd + Odd -> Even`) proved in L0.",
    source: `// Dependent Record Invariants & Parity Algebra (100% L0 in-browser!)
// Try changing \`year = 2024\` to \`year = 2023\` (non-leap Feb 29) and click Check!

pub type Odd  = Int64 where self % 2 != 0
pub type Even = Int64 where self % 2 == 0

pub pure fn add_odds(a Odd, b Odd) Even {
    a + b
}

pub pure fn is_leap_year(y Int) Bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub pure fn days_in_month(y Int, m Int where 1 <= self && self <= 12) Int
    ensures 28 <= result && result <= 31
{
    match m {
        2 => if is_leap_year(y) { 29 } else { 28 }
        4 | 6 | 9 | 11 => 30
        _ => 31
    }
}

pub record Date {
    year  Int where 1 <= self && self <= 9999
    month Int where 1 <= self && self <= 12
    day   Int where 1 <= self && self <= days_in_month(year, month)
}

pub fn valid_leap() Date {
    Date { year = 2024, month = 2, day = 29 }
}

pub fn main() Int {
    let d Date = valid_leap()
    let sum Even = add_odds(3, 5)
    print(d.day)
    print(sum)
    d.day + sum
}
`
  },
  {
    id: "state-machine",
    title: "Code-as-Verification + @ghost",
    pillar: "Code-as-Verification",
    defaultAction: "modelcheck",
    description: "Executable `impl StateMachine` with `@ghost` history field, exhaustive Shared-MIR BFS, paired negative control (`fault_traversed`), and zero runtime overhead.",
    source: `// Pillar 2: Code-as-Verification (impl StateMachine + @verify.model_check + @ghost)
// The EXACT SAME step MIR runs in production AND in the exhaustive model checker.
// @ghost ever_revoked Bool exists only for proof invariants and is ERASED in Cranelift & LLVM!

import std.verify

pub enum LeaseEvent {
    Acquire
    Revoke
}

pub enum LeaseReject {
    Disabled
}

pub record Lease {
    owner Int
    epoch Int
    allow_reopen_bug Bool
    @ghost ever_revoked Bool
}

pub pure fn init_safe() Lease {
    Lease { owner = 0, epoch = 0, allow_reopen_bug = false, ever_revoked = false }
}

pub pure fn init_buggy() Lease {
    Lease { owner = 0, epoch = 0, allow_reopen_bug = true, ever_revoked = false }
}

pub pure fn lease_events(s Lease) List[LeaseEvent] {
    [Acquire, Revoke]
}

impl StateMachine for Lease {
    type Event = LeaseEvent
    type Rejection = LeaseReject

    pub pure fn step(self, event LeaseEvent) Result[Lease, LeaseReject] {
        match event {
            Acquire => {
                if self.owner == 0 && self.epoch < 2 && (self.allow_reopen_bug || self.epoch == 0) {
                    var next = self
                    mutate next {
                        next.owner = 1
                        next.epoch = self.epoch + 1
                    }
                    Ok(next)
                } else {
                    Err(Disabled)
                }
            }
            Revoke => {
                if self.owner == 1 {
                    var next = self
                    mutate next {
                        next.owner = 0
                        next.ever_revoked = true
                    }
                    Ok(next)
                } else {
                    Err(Disabled)
                }
            }
        }
    }
}

pub pure fn revoked_never_reacquires(s Lease) Bool {
    !(s.ever_revoked && s.owner == 1)
}

// Safe baseline: exhaustively explores every reachable state
@verify.model_check(
    init = init_safe,
    events = lease_events,
    invariants = [revoked_never_reacquires],
    max_states = 128
)
pub pure fn verify_lease_safe() Bool { true }

// Paired negative control: proves the invariant is NOT vacuous (fault_traversed = true)
@verify.model_check(
    baseline = verify_lease_safe,
    init = init_buggy,
    events = lease_events,
    invariants = [revoked_never_reacquires],
    expect_violation = "revoked_never_reacquires",
    max_states = 128
)
pub pure fn verify_lease_reopen_bug_caught() Bool { true }
`
  },
  {
    id: "ghost-leak",
    title: "Ghost Non-Interference (E0703)",
    pillar: "Code-as-Verification",
    defaultAction: "check",
    description: "Compile-time non-interference rejects any production branch or write depending on a `@ghost` field before runtime layout erasure.",
    source: `// Ghost Non-Interference (E0703):
// @ghost fields are erased from runtime structs (notice the Ghost Erasure panel!).
// Therefore production code may UPDATE @ghost fields, but may NEVER branch on or return them.
// Click Check to see E0703 reject bad_branch, then fix it to return l.balance!

pub record Ledger {
    balance Int
    @ghost ever_overdrawn Bool
}

// Valid: production update can maintain ghost history
pub pure fn withdraw(l Ledger, amount Int) Ledger {
    let next_bal = l.balance - amount
    Ledger {
        balance = next_bal,
        ever_overdrawn = l.ever_overdrawn || (next_bal < 0)
    }
}

// Invalid (E0703): production control flow depends on erased ghost field!
pub pure fn bad_branch(l Ledger) Int {
    if l.ever_overdrawn { 0 } else { l.balance }
}
`
  },
  {
    id: "liveness-fairness",
    title: "WF vs SF Liveness (Tarjan SCC)",
    pillar: "Code-as-Verification",
    defaultAction: "modelcheck",
    description: "Demonstrates TLA+-grade temporal liveness (`leads_to`): Strong Fairness (`SF`) proves termination across crash cutpoints; Weak Fairness (`WF`) catches the crash-loop lasso.",
    source: `// Temporal Liveness & Fairness (leads_to + weak_fair vs strong_fair):
// A two-phase settlement can suffer a crash before marking settled.
// Under Strong Fairness (SF), MarkSettled eventually fires despite crash interruptions.
// Under Weak Fairness (WF) alone, Taut's Tarjan-SCC checker finds the exact crash-loop lasso!

import std.verify

pub enum OutboxEvent {
    Enqueue
    Settle
    CrashBeforeMark
    MarkSettled
}

pub enum OutboxReject { Disabled }

pub record Outbox {
    pending Bool
    settled_unmarked Bool
    done Bool
}

pub pure fn init_outbox() Outbox {
    Outbox { pending = true, settled_unmarked = false, done = false }
}

pub pure fn outbox_events(s Outbox) List[OutboxEvent] {
    [Enqueue, Settle, CrashBeforeMark, MarkSettled]
}

impl StateMachine for Outbox {
    type Event = OutboxEvent
    type Rejection = OutboxReject

    pub pure fn step(self, ev OutboxEvent) Result[Outbox, OutboxReject] {
        match ev {
            Enqueue => Err(Disabled)
            Settle => {
                if self.pending && !self.settled_unmarked && !self.done {
                    var next = self
                    mutate next { next.settled_unmarked = true }
                    Ok(next)
                } else {
                    Err(Disabled)
                }
            }
            CrashBeforeMark => {
                if self.settled_unmarked {
                    var next = self
                    mutate next { next.settled_unmarked = false }
                    Ok(next)
                } else {
                    Err(Disabled)
                }
            }
            MarkSettled => {
                if self.settled_unmarked {
                    var next = self
                    mutate next {
                        next.pending = false
                        next.settled_unmarked = false
                        next.done = true
                    }
                    Ok(next)
                } else {
                    Err(Disabled)
                }
            }
        }
    }
}

pub pure fn is_pending(s Outbox) Bool { s.pending }
pub pure fn is_done(s Outbox) Bool { s.done }
pub pure fn consistent(s Outbox) Bool { !(s.done && s.pending) }

// PASS: Strong fairness on MarkSettled proves pending ~> done
@verify.model_check(
    init = init_outbox,
    events = outbox_events,
    invariants = [consistent],
    leads_to = [(is_pending, is_done)],
    weak_fair = [Settle],
    strong_fair = [MarkSettled],
    max_states = 64
)
pub pure fn verify_liveness_with_sf() Bool { true }

// NEGATIVE CONTROL: Weak fairness alone fails via Settle -> CrashBeforeMark lasso!
@verify.model_check(
    init = init_outbox,
    events = outbox_events,
    invariants = [consistent],
    leads_to = [(is_pending, is_done)],
    weak_fair = [Settle, MarkSettled],
    expect_violation = "leads_to::is_pending~>is_done",
    max_states = 64
)
pub pure fn verify_wf_catches_crash_loop() Bool { true }
`
  },
  {
    id: "protocol-desugar",
    title: "Lock Lattice & Fenced Lease + TLA+",
    pillar: "Code-as-Verification",
    defaultAction: "modelcheck",
    description: "Deadlock-free `@lock.lattice` enum + executable `impl StateMachine` with `@verify.model_check` + instant TLA+ export.",
    source: `// Deadlock-Free @lock.lattice (pure-Taut std.lock) + Executable StateMachine + TLA+ Export
// Click "Model Check" to run Shared-MIR BFS, or click "TLA+" to view generated TLA+!

import std.lock
import std.verify

@lock.lattice
pub enum KernelLocks {
    SessionLock
    StorageTxnLock
    ReceiptLock
}

@lock.acquires(KernelLocks.SessionLock, KernelLocks.StorageTxnLock, KernelLocks.ReceiptLock)
pub fn commit_turn_safely(epoch Int) Int {
    epoch + 1
}

pub enum FenceEvent {
    Worker2Takeover
    Worker1FencedCommit
    DropStorageFence
}

pub enum FenceReject { Disabled }

pub record FencedLease {
    auth_epoch   Int
    w1_epoch     Int
    w2_epoch     Int
    stale_commit Bool
    @ghost ever_fenced Bool
}

pub pure fn init_fence() FencedLease {
    FencedLease { auth_epoch = 1, w1_epoch = 1, w2_epoch = 0, stale_commit = false, ever_fenced = false }
}

pub pure fn fence_safe_events(s FencedLease) List[FenceEvent] {
    [Worker2Takeover, Worker1FencedCommit]
}

pub pure fn fence_fault_events(s FencedLease) List[FenceEvent] {
    [Worker2Takeover, Worker1FencedCommit, DropStorageFence]
}

pub pure fn no_stale_commit(s FencedLease) Bool { !s.stale_commit }
pub pure fn epoch_positive(s FencedLease) Bool { s.auth_epoch >= 1 }

@verify.model_check(
    name = "safe_fence",
    init = init_fence,
    events = fence_safe_events,
    invariants = [no_stale_commit, epoch_positive],
    max_states = 128
)
@verify.model_check(
    name = "fault_drop_fence",
    baseline = safe_fence,
    fault_action = DropStorageFence,
    init = init_fence,
    events = fence_fault_events,
    invariants = [no_stale_commit, epoch_positive],
    expect_violation = "no_stale_commit",
    max_states = 128
)
impl StateMachine for FencedLease {
    type Event = FenceEvent
    type Rejection = FenceReject

    pub pure fn step(self, ev FenceEvent) Result[FencedLease, FenceReject] {
        match ev {
            Worker2Takeover => if self.auth_epoch < 3 {
                let ne = self.auth_epoch + 1
                Ok(FencedLease { auth_epoch = ne, w1_epoch = self.w1_epoch, w2_epoch = ne + 1, stale_commit = self.stale_commit, ever_fenced = true })
            } else { Err(Disabled) }
            Worker1FencedCommit => if self.w1_epoch == self.auth_epoch {
                Ok(FencedLease { auth_epoch = self.auth_epoch, w1_epoch = self.w1_epoch, w2_epoch = self.w2_epoch, stale_commit = false, ever_fenced = self.ever_fenced })
            } else { Err(Disabled) }
            DropStorageFence => if self.w1_epoch < self.auth_epoch {
                Ok(FencedLease { auth_epoch = self.auth_epoch, w1_epoch = self.w1_epoch, w2_epoch = self.w2_epoch, stale_commit = true, ever_fenced = self.ever_fenced })
            } else { Err(Disabled) }
        }
    }
}
`
  },
  {
    id: "zero-gc-systems",
    title: "Zero-GC Systems (@ffi.repr(C))",
    pillar: "Systems & Perceus",
    defaultAction: "run",
    description: "Deterministic `@ffi.repr(C)` layout, `@mem.no_heap` zero-GC numeric loop, and value semantics verified and executed in Shared-MIR.",
    source: `// Pillar 3: Zero-GC Perceus Systems & Deterministic C-ABI Layout
// Click "Run" to execute in Shared-MIR, or "MIR" to inspect typed SSA blocks!

import std.ffi
import std.mem

@ffi.repr(C)
pub record PacketHeader {
    magic Int
    length Int
    checksum Int
}

@mem.no_heap
pub pure fn checksum_series(n Int where 0 <= self && self <= 1000) Int {
    var acc Int = 0
    var i Int = 1
    while i <= n {
        acc = acc + (i * 31)
        i = i + 1
    }
    acc
}

pub fn main() Int {
    let c = checksum_series(10)
    let hdr = PacketHeader { magic = 2026, length = 64, checksum = c }
    print(hdr.checksum)
    hdr.checksum
}
`
  },
  {
    id: "ordinary-taut",
    title: "Zero-Boilerplate Ordinary Taut",
    pillar: "Ergonomics",
    defaultAction: "run",
    description: "Everyday Taut requires ZERO proof annotations: clean records, enums, exhaustive `match`, `mutate`, and collections.",
    source: `// Progressive Formalism: Zero Extra Syntax for Everyday Code
// Write ordinary, readable code — add \`where\`, \`@ghost\`, or \`@verify.model_check\` only where invariants matter.

pub enum OrderEvent {
    AddItem(Int)
    ApplyCoupon(Int)
    Close
}

pub record Cart {
    subtotal Int
    discount Int
    closed Bool
}

pub pure fn apply_event(cart Cart, ev OrderEvent) Cart {
    if cart.closed {
        return cart
    }
    match ev {
        AddItem(price) => {
            var next = cart
            mutate next { next.subtotal = cart.subtotal + price }
            next
        }
        ApplyCoupon(off) => {
            var next = cart
            mutate next { next.discount = cart.discount + off }
            next
        }
        Close => {
            var next = cart
            mutate next { next.closed = true }
            next
        }
    }
}

pub fn main() Int {
    var c = Cart { subtotal = 0, discount = 0, closed = false }
    c = apply_event(c, AddItem(120))
    c = apply_event(c, AddItem(80))
    c = apply_event(c, ApplyCoupon(25))
    c = apply_event(c, Close)
    let total = c.subtotal - c.discount
    print(total)
    total
}
`
  },
  {
    id: "zero-annot-safety",
    title: "Zero-Annotation Auto Bounds & NSW",
    pillar: "Zero-Annotation Formal",
    defaultAction: "run",
    description: "Ordinary loops with ZERO proof annotations: Taut automatically proves countdown & forward bounds elision and overflow-free (nsw) arithmetic before codegen.",
    source: `// Zero-Annotation Automatic Formal Verification
// ZERO where / requires / invariant clauses written — click Check or Run to inspect
// automatic bounds-check elision and overflow-free (nsw) proofs!

pub pure fn sum_forward(xs List[Int]) Int {
    var acc = 0
    for i in 0..len(xs) {
        acc += xs[i]
    }
    acc
}

pub pure fn sum_countdown(xs List[Int]) Int {
    var acc = 0
    var i = len(xs)
    while i > 0 {
        i -= 1
        acc += xs[i]
    }
    acc
}

pub fn main() Int {
    let data = [10, 20, 30, 40]
    let f = sum_forward(data)
    let r = sum_countdown(data)
    print(f)
    print(r)
    f + r
}
`
  }
];
