# Verified Wallet — Literate Taut Example

<!-- taut:literate -->

This Markdown document **is** a directly executable, formally verified Taut source file!
You can read it as documentation, and compile, verify, run, or test it directly:

```bash
taut check   examples/literate/verified_wallet.md
taut run     examples/literate/verified_wallet.md
taut test    examples/literate/verified_wallet.md
taut build   examples/literate/verified_wallet.md -o /tmp/wallet && /tmp/wallet
taut doctest examples/literate/verified_wallet.md
```

Every fenced `` ```taut `` block below is extracted with **1-to-1 line and byte offset preservation**,
so compiler diagnostics point to the exact line inside this `.md` file.

## 1. Domain types & `@must_use` error codes

Ordinary return values may be ignored without `let _ =`, while `Result[T, E]` and any type or
function marked `@must_use` must be handled or explicitly discarded via `discard <expr>`.

```taut
import std.core.types

@must_use("check transfer status before continuing")
pub enum TransferStatus {
    Settled,
    InsufficientFunds,
}

pub record Wallet {
    balance types.NonNegative
    limit   types.Positive
    where self.balance <= self.limit
}
```

## 2. Verified state transitions

Because `Wallet` carries a record invariant (`balance <= limit`), L0/Z3 proves at compile time
that `deposit` and `withdraw` can never violate the invariant:

```taut
pub pure fn deposit(w Wallet, amount types.Positive) Result[Wallet, Text] {
    if w.balance + amount <= w.limit {
        Ok(Wallet { balance = w.balance + amount, limit = w.limit })
    } else {
        Err("deposit exceeds wallet limit")
    }
}

pub pure fn withdraw(w Wallet, amount types.Positive) (Wallet, TransferStatus) {
    if amount <= w.balance {
        (Wallet { balance = w.balance - amount, limit = w.limit }, Settled)
    } else {
        (w, InsufficientFunds)
    }
}
```

## 3. Compile-time negative controls (verified by `taut doctest`)

Negative examples marked `compile_fail=<CODE>` are skipped during `taut run`/`taut build` of the
literate program, and **verified to fail with that exact diagnostic** by `taut doctest`:

```taut,compile_fail=E0822
@must_use("must check transfer status")
pub enum Status { OkStatus, Failed }

fn try_op() Status { OkStatus }

pub fn bad_ignore() Int {
    try_op()   // E0822: unused @must_use value!
    0
}
```

```taut,compile_fail=E0410
pub type Positive = Int where self > 0
pub pure fn bad_wallet() Positive { 0 }
```

## 4. Executable `main()` and inline `test fn`

```taut
pub fn log_balance(label Text, b Int) Int {
    print(label, b)
    b
}

@test
fn wallet_deposit_and_withdraw() {
    let w0 = Wallet { balance = 100, limit = 500 }
    let w1 = match deposit(w0, 50) {
        Ok(next) => next
        Err(_) => w0
    }
    assert w1.balance == 150
    let (w2, st) = withdraw(w1, 40)
    assert w2.balance == 110
    discard st
}

pub fn main() Int {
    let w0 = Wallet { balance = 100, limit = 500 }
    let w1 = match deposit(w0, 250) {
        Ok(next) => next
        Err(_) => w0
    }
    // Non-@must_use return values can be ignored cleanly without `let _ =`:
    log_balance("after deposit:", w1.balance)
    // Intentionally ignoring a `Result` requires explicit `discard`:
    discard deposit(w1, 999)
    assert w1.balance == 350
    0
}
```
