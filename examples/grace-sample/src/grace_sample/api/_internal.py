# Helper module that the manifest does NOT declare — used to seed an
# undeclared-edge drift entry that `cargo run -- verify` should report.


def next_id() -> int:
    return 42
