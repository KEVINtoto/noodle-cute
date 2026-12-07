//! Host benchmarks for compact layouts with flat and hierarchical shapes.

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

use noodle_cute::algebra::{
    coalesce, complement_with, composition, logical_divide, logical_product, right_inverse,
};
use noodle_cute::integer::{Int, int, uint};
use noodle_cute::layout::Layout;
use noodle_cute::shape::row_major_idx2crd;
use noodle_cute::tuple::{Nil, Til};
use noodle_cute::{int_tuple, tuple};
use test::Bencher;

type Pair<A, B> = Til<A, Til<B, Nil>>;
type Quad<A, B, C, D> = Til<A, Til<B, Pair<C, D>>>;
type Static2 = Layout<Pair<Int<64>, Int<32>>, Pair<Int<1>, Int<64>>>;
type Mixed2 = Layout<Pair<Int<64>, int>, Pair<Int<1>, int>>;
type Dynamic2 = Layout<Pair<int, int>, Pair<int, int>>;
type FourTwos = Quad<Int<2>, Int<2>, Int<2>, Int<2>>;
type Static8 = Layout<
    Pair<FourTwos, FourTwos>,
    Pair<Quad<Int<1>, Int<2>, Int<4>, Int<8>>, Quad<Int<16>, Int<32>, Int<64>, Int<128>>>,
>;
type Mixed8 = Layout<
    Pair<FourTwos, Quad<Int<2>, Int<2>, Int<2>, int>>,
    Pair<Quad<Int<1>, Int<2>, Int<4>, Int<8>>, Quad<Int<16>, Int<32>, Int<64>, int>>,
>;
type DynamicQuad = Quad<int, int, int, int>;
type Dynamic8 = Layout<Pair<DynamicQuad, DynamicQuad>, Pair<DynamicQuad, DynamicQuad>>;

fn static_2() -> Static2 {
    Layout::new(
        int_tuple![Int::<64>, Int::<32>],
        int_tuple![Int::<1>, Int::<64>],
    )
}

fn mixed_2() -> Mixed2 {
    Layout::new(int_tuple![Int::<64>, 32], int_tuple![Int::<1>, 64])
}

fn dynamic_2() -> Dynamic2 {
    Layout::new(int_tuple![64, 32], int_tuple![1, 64])
}

fn static_8() -> Static8 {
    Layout::new(
        int_tuple![
            (Int::<2>, Int::<2>, Int::<2>, Int::<2>),
            (Int::<2>, Int::<2>, Int::<2>, Int::<2>)
        ],
        int_tuple![
            (Int::<1>, Int::<2>, Int::<4>, Int::<8>),
            (Int::<16>, Int::<32>, Int::<64>, Int::<128>)
        ],
    )
}

fn mixed_8() -> Mixed8 {
    Layout::new(
        int_tuple![
            (Int::<2>, Int::<2>, Int::<2>, Int::<2>),
            (Int::<2>, Int::<2>, Int::<2>, 2)
        ],
        int_tuple![
            (Int::<1>, Int::<2>, Int::<4>, Int::<8>),
            (Int::<16>, Int::<32>, Int::<64>, 128)
        ],
    )
}

fn dynamic_8() -> Dynamic8 {
    Layout::new(
        int_tuple![(2, 2, 2, 2), (2, 2, 2, 2)],
        int_tuple![(1, 2, 4, 8), (16, 32, 64, 128)],
    )
}

macro_rules! layout_benches {
    ($layout:ident, |$value:ident| { $($name:ident => $operation:expr),+ $(,)? }) => {
        $(
        #[bench]
        fn $name(b: &mut Bencher) {
            let layout = $layout();
            b.iter(|| {
                let $value = black_box(layout);
                black_box($operation)
            });
        }
        )+
    };
}

const INDEX_2: int = 977;
const INDEX_8: int = 173;
const ROW_MAJOR_INDEX_8: uint = INDEX_8 as uint;
const COMPOSITION_LINEAR: Layout<Int<32>, Int<4>> = Layout::new(Int::<32>, Int::<4>);
const COMPOSITION_TILE: Pair<Layout<Int<32>, Int<2>>, Layout<Int<8>, Int<4>>> = tuple![
    Layout::new(Int::<32>, Int::<2>),
    Layout::new(Int::<8>, Int::<4>)
];
const DIVIDE_TILE: Pair<Int<8>, Int<4>> = int_tuple![Int::<8>, Int::<4>];
const PRODUCT_TILE: Layout<Int<2>, Int<1>> = Layout::new(Int::<2>, Int::<1>);

layout_benches!(static_2, |layout| {
    size_static_leaves2 => layout.size(),
    cosize_static_leaves2 => layout.cosize(),
    index_static_leaves2 => layout(black_box(INDEX_2)),
    coalesce_static_leaves2 => coalesce(layout),
    composition_static => composition(layout, black_box(COMPOSITION_LINEAR)),
    composition_modewise_static => composition(layout, COMPOSITION_TILE),
    complement_static => complement_with(layout, Int::<4096>),
    logical_divide_static => logical_divide(layout, DIVIDE_TILE),
    logical_product_static => logical_product(layout, PRODUCT_TILE),
    right_inverse_static => right_inverse(layout),
});

layout_benches!(mixed_2, |layout| {
    size_mixed_leaves2 => layout.size(),
    cosize_mixed_leaves2 => layout.cosize(),
    index_mixed_leaves2 => layout(black_box(INDEX_2)),
    coalesce_mixed_leaves2 => coalesce(layout),
    composition_mixed => composition(layout, black_box(COMPOSITION_LINEAR)),
    composition_modewise_mixed => composition(layout, COMPOSITION_TILE),
    complement_mixed => complement_with(layout, Int::<4096>),
    logical_divide_mixed => logical_divide(layout, DIVIDE_TILE),
    logical_product_mixed => logical_product(layout, PRODUCT_TILE),
    right_inverse_mixed => right_inverse(layout),
});

layout_benches!(dynamic_2, |layout| {
    size_dynamic_leaves2 => layout.size(),
    cosize_dynamic_leaves2 => layout.cosize(),
    index_dynamic_leaves2 => layout(black_box(INDEX_2)),
    coalesce_dynamic_leaves2 => coalesce(layout),
    composition_dynamic => composition(layout, black_box(COMPOSITION_LINEAR)),
    composition_modewise_dynamic => composition(layout, COMPOSITION_TILE),
    complement_dynamic => complement_with(layout, Int::<4096>),
    logical_divide_dynamic => logical_divide(layout, DIVIDE_TILE),
    logical_product_dynamic => logical_product(layout, PRODUCT_TILE),
    right_inverse_dynamic => right_inverse(layout),
});

layout_benches!(static_8, |layout| {
    size_static_leaves8 => layout.size(),
    cosize_static_leaves8 => layout.cosize(),
    index_static_leaves8 => layout(black_box(INDEX_8)),
    coalesce_static_leaves8 => coalesce(layout),
    row_major_idx2crd_static_leaves8 => row_major_idx2crd(black_box(ROW_MAJOR_INDEX_8), &layout.shape),
});

layout_benches!(mixed_8, |layout| {
    size_mixed_leaves8 => layout.size(),
    cosize_mixed_leaves8 => layout.cosize(),
    index_mixed_leaves8 => layout(black_box(INDEX_8)),
    coalesce_mixed_leaves8 => coalesce(layout),
    row_major_idx2crd_mixed_leaves8 => row_major_idx2crd(black_box(ROW_MAJOR_INDEX_8), &layout.shape),
});

layout_benches!(dynamic_8, |layout| {
    size_dynamic_leaves8 => layout.size(),
    cosize_dynamic_leaves8 => layout.cosize(),
    index_dynamic_leaves8 => layout(black_box(INDEX_8)),
    coalesce_dynamic_leaves8 => coalesce(layout),
    row_major_idx2crd_dynamic_leaves8 => row_major_idx2crd(black_box(ROW_MAJOR_INDEX_8), &layout.shape),
});

#[test]
fn benchmark_fixtures_agree_across_static_mixed_and_dynamic() {
    macro_rules! check_compact {
        ($layout:expr, $size:expr) => {{
            let layout = $layout;
            let coalesced = coalesce(layout);
            assert_eq!(
                (layout.size(), layout.cosize(), coalesced.size()),
                ($size, $size, $size)
            );
            for i in 0..$size {
                assert_eq!((layout(i), coalesced(i)), (i, i));
            }
        }};
    }

    macro_rules! check_algebra {
        ($layout:expr) => {{
            let layout = $layout;
            let composed = composition(layout, COMPOSITION_TILE);
            let complement = complement_with(layout, Int::<4096>);
            let divided = logical_divide(layout, DIVIDE_TILE);
            let inverse = right_inverse(layout);
            assert_eq!(
                (
                    composed.size(),
                    complement.size(),
                    divided.size(),
                    inverse.size()
                ),
                (256, 2, 2048, 2048)
            );
            for i in 0..256 {
                assert_eq!(composed(i), 2 * (i % 32) + 256 * (i / 32));
            }
            assert_eq!((complement(0), complement(1)), (0, 2048));
            for i in 0..2048 {
                assert_eq!((divided(i), layout(inverse(i))), (i, i));
            }
        }};
    }

    check_compact!(static_2(), 2048);
    check_compact!(mixed_2(), 2048);
    check_compact!(dynamic_2(), 2048);
    check_compact!(static_8(), 256);
    check_compact!(mixed_8(), 256);
    check_compact!(dynamic_8(), 256);
    check_algebra!(static_2());
    check_algebra!(mixed_2());
    check_algebra!(dynamic_2());

    let composed_static = composition(static_2(), COMPOSITION_LINEAR);
    let composed_mixed = composition(mixed_2(), COMPOSITION_LINEAR);
    let composed_dynamic = composition(dynamic_2(), COMPOSITION_LINEAR);
    assert_eq!(
        (
            composed_static.size(),
            composed_mixed.size(),
            composed_dynamic.size()
        ),
        (32, 32, 32)
    );
    for i in 0..32 {
        assert_eq!(
            (composed_static(i), composed_mixed(i), composed_dynamic(i)),
            (4 * i, 4 * i, 4 * i)
        );
    }

    let product_static = logical_product(static_2(), PRODUCT_TILE);
    let product_mixed = logical_product(mixed_2(), PRODUCT_TILE);
    let product_dynamic = logical_product(dynamic_2(), PRODUCT_TILE);
    assert_eq!(
        (
            product_static.size(),
            product_mixed.size(),
            product_dynamic.size()
        ),
        (4096, 4096, 4096)
    );
    for i in 0..4096 {
        assert_eq!(
            (product_static(i), product_mixed(i), product_dynamic(i)),
            (i, i, i)
        );
    }

    let expected = int_tuple![(1, 0, 1, 0), (1, 1, 0, 1)];
    assert_eq!(
        row_major_idx2crd(ROW_MAJOR_INDEX_8, &static_8().shape),
        expected
    );
    assert_eq!(
        row_major_idx2crd(ROW_MAJOR_INDEX_8, &mixed_8().shape),
        expected
    );
    assert_eq!(
        row_major_idx2crd(ROW_MAJOR_INDEX_8, &dynamic_8().shape),
        expected
    );
}
