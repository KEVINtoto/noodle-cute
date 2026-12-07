# noodle-cute (unstable)

`noodle-cute` provides a device-independent (`#![no_std]`) foundation for CuTe-style hierarchical layouts and tensor algorithms in Rust.
It uses static integers (`Int<N>`) and nested heterogeneous tuples to represent structures such as shapes and strides, keeping compile-time values in their types while supporting runtime parameters (`int`).

When types can be determined at compile time, `noodle-cute` evaluates layout and tensor mappings at compile time and rejects constraint violations as compile-time errors.
When runtime parameters are used, layout and tensor mappings are evaluated at runtime and constraints are checked dynamically (panicking on invalid inputs).

## Toolchain and Dependencies

The repository pins its Rust toolchain in [rust-toolchain.toml](rust-toolchain.toml) and declares its edition and dependencies (zero external runtime dependencies) in [Cargo.toml](Cargo.toml). Refer to those two files for exact versions and settings.

This project relies on several unstable Rust features, including `min_generic_const_args`, `generic_const_args`, `macroless_generic_const_args`, `generic_const_items`, and `const_trait_impl` (see [src/lib.rs](src/lib.rs) for the complete list).
The Cargo configuration in [.cargo/config.toml](.cargo/config.toml) sets `RUSTC_BOOTSTRAP=1` and passes `-Znext-solver=globally` to both `rustc` and `rustdoc`.
Downstream crates that instantiate static `Int<N>` generic const arguments or `const` trait operations must enable the corresponding feature gates and `-Znext-solver=globally` as well (see [examples/](examples/)).

Install the pinned toolchain, then run the test suite and build API documentation from the repository root. When invoked through `rustup`, Cargo automatically selects the toolchain specified in [rust-toolchain.toml](rust-toolchain.toml).

```sh
rustup toolchain install 1.99.1 --component rust-src --component rustfmt --component clippy --component rust-analyzer
cargo test
cargo doc --no-deps
```

## Quick Start

See [examples/](examples/) for end-to-end Rust usage patterns:

- [examples/copy_walkthrough.rs](examples/copy_walkthrough.rs): three-stage copy layout analysis (`greatest_common_domain`, `nullspace`, `right_inverse`, and vectorization) compared against `reference::copy`.
- [examples/gemm_walkthrough.rs](examples/gemm_walkthrough.rs): unified CuTe GEMM covering BLAS variants, batched/broadcast GEMM, `einfold!` / `einsum!`, and `im2col_padded` convolution.
- [examples/visualize.rs](examples/visualize.rs): exporting text tables, standalone SVGs, and an interactive HTML layout inspector using the standalone visualization module in [tools/](tools/).

Run any example from the repository root:

```sh
cargo run --example copy_walkthrough
cargo run --example gemm_walkthrough
cargo run --example visualize -- tmp/noodle-cute-viz
```

## Repository Layout

```text
noodle-cute/
├── src/       # core no_std layout algebra, tensor, and algorithm library
├── tools/     # standalone visualization module, embedded browser assets, and compile-cost benchmark script
├── examples/  # runnable walkthroughs and visualization export example
├── tests/     # integration tests and compile-fail diagnostic tests
└── benches/   # runtime benchmarks and compile-cost fixtures
```

Inside `src/`, the library is organized from lowest to highest layer:

`integer` -> `f2` -> `tuple` / `slice` / `array` -> `basis` -> `shape` / `stride` -> `layout` -> `algebra` / `swizzle` -> `tensor` -> `algorithm`

## Documentation

Run `cargo doc --no-deps` to generate the API documentation at `target/doc/noodle_cute/index.html`.

## Tests and Benchmarks

Run from the repository root (`noodle-cute/`) with the toolchain pinned in [rust-toolchain.toml](rust-toolchain.toml):

```sh
cargo test                                      # unit, integration, diagnostic, and doc tests
cargo test --offline --benches                  # run each benchmark workload and verify its results
cargo bench --offline --bench layout            # layout queries and algebra
cargo bench --offline --bench layout -- leaves8 # filter by benchmark name
cargo bench --offline --bench tensor            # tensor reads and copies
```

`layout` compares static `Int<N>`, mixed, and dynamic `int` leaves on the same compact two-leaf and hierarchical eight-leaf mappings. The two-leaf suite covers linear and mode-wise composition, complement, logical divide, logical product, and right inverse across all three variants. The eight-leaf suite also measures row-major coordinate decomposition.

`tensor` times single reads from a 32×32 tensor with a row pitch of 40 elements, and compares `copy` with `reference::copy` on 32×32 contiguous and transposing copies. Copy throughput uses 4 KiB of payload per iteration. Both targets build fixtures outside the timed loop and use `black_box` to keep operands and results observable. Static results that fold at compile time can approach the timing loop's overhead.

The compilation-cost benchmark ([tools/compile_cost.py](tools/compile_cost.py)) measures clean, downstream-only rebuild, and no-op Cargo builds and checks, plus stripped release executable sizes. Static fixtures instantiate a distinct type per extent; mixed and dynamic fixtures reuse one type across the same extent values and run the same checked workload. Run with a new (non-existent) output directory:

```sh
python3 tools/compile_cost.py --samples 3 --instances 1 8 32 --output tmp/noodle-cute-compile
```

The output directory contains a Markdown summary, raw samples and configuration in JSON, Cargo timing reports, and the generated crates and build artifacts under `work/`.

## Visualization

The visualization helpers live as a standalone, `no_std`-compatible module in [tools/](tools/) (`tools/mod.rs`, `tools/svg.rs`, `tools/html.rs`, and embedded browser assets `tools/report.{css,html,js}`) outside the core `noodle_cute` crate. Examples and tests include it directly via `#[path = "../tools/mod.rs"] mod visualization;`.

Generate an offline layout inspector and SVGs from the repository root:

```sh
cargo run --offline --example visualize -- tmp/noodle-cute-viz
```

Open `tmp/noodle-cute-viz/index.html` in a browser. Select a logical coordinate or a destination to highlight its mapping in both grids. The inspector lists the sources of shared offsets. Compare layouts with matching logical shapes, inspect COPY and MMA thread–value maps, or export the visible grids as SVG. Bank colors group element offsets modulo the chosen bank count.

The [tools/mod.rs](tools/mod.rs) module writes to `core::fmt::Write` and works without an allocator. Use `write_table` for rank-one through rank-four layouts and tensors, `write_svg` or `write_svg_with_color` (with helpers such as `bank_color_32x`) for rank-one and rank-two grids, and `write_svg_inv` or `write_svg_tv` for mappings into an explicit two-dimensional tile. Supply one scratch entry per tile cell for either inverse view. Use `HtmlReport` to collect named datasets in a single self-contained HTML document. See [examples/visualize.rs](examples/visualize.rs) for each export from Rust.

## References

- [PyCuTe](https://github.com/NVlabs/CuTe): Python reference implementation of CuTe layouts and layout algebra.
- [CuTe in NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/tree/main/include/cute): C++ headers for CuTe integer tuples, layouts, tensors, and related operations.

## License

SPDX-License-Identifier: Apache-2.0, derived from [PyCuTe](https://github.com/NVlabs/CuTe/blob/main/LICENSE.txt).
