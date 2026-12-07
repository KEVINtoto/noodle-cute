#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    const_trait_impl
)]
#![allow(incomplete_features)]

include!("typed.rs");

#[inline(never)]
fn instance(n: int) {
    typed_workload!(
        Layout::new(int_tuple![2, (3, n)], int_tuple![1, (2, 6)]),
        n,
        black_box(12 * n)
    );
}
