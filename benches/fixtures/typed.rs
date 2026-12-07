use core::hint::black_box;

use noodle_cute::algebra::{coalesce, complement_with, composition, logical_divide, right_inverse};
use noodle_cute::integer::{Int, int};
use noodle_cute::layout::Layout;
use noodle_cute::{int_tuple, tuple};

macro_rules! typed_workload {
    ($layout:expr, $n:expr, $cotarget:expr) => {{
        let layout = black_box($layout);
        let size: int = 6 * $n;
        let last = black_box(size - 1);
        let coalesced = coalesce(layout);
        let composed = composition(layout, tuple![Layout::new(Int::<1>, Int::<2>), ..]);
        let complement = complement_with(layout, $cotarget);
        let divided = logical_divide(layout, tuple![Int::<2>, ..]);
        let inverse = right_inverse(layout);
        let actual = black_box([
            layout.size(),
            layout.cosize(),
            layout(last),
            coalesced.size(),
            composed(black_box(size / 2 - 1)),
            complement(black_box(1 as int)),
            divided(last),
            inverse(last),
        ]);
        assert_eq!(
            actual,
            [
                size,
                size,
                size - 1,
                size,
                size - 2,
                size,
                size - 1,
                size - 1,
            ]
        );
    }};
}
