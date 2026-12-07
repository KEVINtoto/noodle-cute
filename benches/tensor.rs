//! Host benchmarks for padded tensor reads and contiguous or transposing copies.

#![feature(
    test,
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    const_trait_impl
)]
#![allow(incomplete_features)]

extern crate test;

use core::hint::black_box;

use noodle_cute::algorithm::{copy, reference};
use noodle_cute::int_tuple;
use noodle_cute::integer::{Int, int};
use noodle_cute::layout::Layout;
use noodle_cute::tensor::Tensor;
use test::Bencher;

const SIDE: int = 32;
const PITCH: int = 40;
const READ_STORAGE: usize = (SIDE * PITCH) as usize;
const COPY_ELEMENTS: usize = (SIDE * SIDE) as usize;

macro_rules! bench_read {
    ($name:ident, $shape:expr, $stride:expr) => {
        #[bench]
        fn $name(b: &mut Bencher) {
            let data: [int; READ_STORAGE] = core::array::from_fn(|i| i as int);
            let tensor = Tensor::from_slice(&data, Layout::new($shape, $stride));
            let row: int = 17;
            let col: int = 11;
            let coord = int_tuple![row, col];
            assert_eq!(tensor.at(coord), row * PITCH + col);
            b.iter(|| black_box(black_box(tensor).at(black_box(coord))));
        }
    };
}

bench_read!(
    read_padded_static,
    int_tuple![Int::<SIDE>, Int::<SIDE>],
    int_tuple![Int::<PITCH>, Int::<1>]
);
bench_read!(
    read_padded_mixed,
    int_tuple![Int::<SIDE>, SIDE],
    int_tuple![PITCH, Int::<1>]
);
bench_read!(
    read_padded_dynamic,
    int_tuple![SIDE, SIDE],
    int_tuple![PITCH, 1 as int]
);

macro_rules! bench_copy {
    ($name:ident, $copy:path, $dst_stride:expr, |$offset:ident| $expected:expr) => {
        #[bench]
        fn $name(b: &mut Bencher) {
            let data: [int; COPY_ELEMENTS] = core::array::from_fn(|i| i as int);
            let mut out = [-1; COPY_ELEMENTS];
            let shape = int_tuple![Int::<SIDE>, Int::<SIDE>];
            let src =
                Tensor::from_slice(&data, Layout::new(shape, int_tuple![Int::<1>, Int::<SIDE>]));
            let mut dst = Tensor::from_slice_mut(&mut out, Layout::new(shape, $dst_stride));
            b.bytes = size_of_val(&data) as u64;
            b.iter(|| $copy(black_box(src), black_box(&mut dst)));

            for (offset, value) in out.into_iter().enumerate() {
                let $offset = offset as int;
                assert_eq!(value, $expected);
            }
        }
    };
}

bench_copy!(
    copy_contiguous,
    copy,
    int_tuple![Int::<1>, Int::<SIDE>],
    |i| i
);
bench_copy!(
    reference_copy_contiguous,
    reference::copy,
    int_tuple![Int::<1>, Int::<SIDE>],
    |i| i
);
bench_copy!(
    copy_transpose,
    copy,
    int_tuple![Int::<SIDE>, Int::<1>],
    |i| (i % SIDE) * SIDE + i / SIDE
);
bench_copy!(
    reference_copy_transpose,
    reference::copy,
    int_tuple![Int::<SIDE>, Int::<1>],
    |i| (i % SIDE) * SIDE + i / SIDE
);
