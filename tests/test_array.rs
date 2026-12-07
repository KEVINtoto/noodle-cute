#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    const_trait_impl,
    const_cmp
)]
#![allow(incomplete_features)]

use noodle_cute::array::{
    ArrayTuple, FLAT_LEAVES_USIZE, ToArray, ToFlatTuple, from_array, to_array, to_int_array,
};
use noodle_cute::f2::{F2, f2};
use noodle_cute::integer::{Int, int};
use noodle_cute::tuple::{Item, LeafProfile, Nil, Til};
use noodle_cute::{int_tuple, tuple};

#[derive(Clone, Copy, Debug)]
struct Tag(int);

const impl PartialEq for Tag {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}

const impl Eq for Tag {}

const impl Item for Tag {
    const RANK: int = 1;
    const DEPTH: int = 0;
    const LEAVES: int = 1;
    type Profile = LeafProfile;
}

#[test]
fn flat_tuple_and_array_round_trip_in_const_and_runtime() {
    const EMPTY_ARR: [int; 0] = to_int_array(Nil);
    const EMPTY_TUP: Nil = from_array(EMPTY_ARR);
    assert_eq!(EMPTY_ARR, [0i32; 0]);
    assert_eq!(EMPTY_TUP, Nil);
    assert_eq!(FLAT_LEAVES_USIZE::<Nil>, 0);

    const ARR: [int; 4] = [3, -1, 0, 42];
    const TUP: ArrayTuple<int, 4> = from_array(ARR);
    const ROUND: [int; 4] = to_array(TUP);
    assert_eq!(TUP, int_tuple![3i32, -1i32, 0i32, 42i32]);
    assert_eq!(ROUND, ARR);
    assert_eq!(ARR.to_flat_tuple(), TUP);
    assert_eq!(TUP.to_array(), ARR);
    assert_eq!(to_int_array(TUP), ARR);
    assert_eq!(FLAT_LEAVES_USIZE::<ArrayTuple<int, 4>>, 4);

    let dyn_arr = [7i32, 8i32, 9i32];
    let dyn_tup = from_array(dyn_arr);
    assert_eq!(dyn_tup, int_tuple![7i32, 8i32, 9i32]);
    assert_eq!(dyn_tup.to_array(), dyn_arr);
}

#[test]
fn mixed_static_and_dynamic_int_and_f2_tuples_convert_to_arrays() {
    const MIXED_INT: Til<Int<64>, Til<int, Til<Int<-5>, Nil>>> =
        int_tuple![Int::<64>, 32i32, Int::<-5>];
    const MIXED_ARR: [int; 3] = to_int_array(MIXED_INT);
    assert_eq!(MIXED_ARR, [64, 32, -5]);
    assert_eq!(to_array(MIXED_INT), [64, 32, -5]);
    assert_eq!(from_array(MIXED_ARR), int_tuple![64i32, 32i32, -5i32]);

    const ALL_STATIC: Til<Int<2>, Til<Int<2>, Nil>> = int_tuple![Int::<2>, Int::<2>];
    const STATIC_ELEMS: [Int<2>; 2] = ALL_STATIC.to_array();
    assert_eq!(STATIC_ELEMS, [Int::<2>, Int::<2>]);
    assert_eq!(from_array(STATIC_ELEMS), ALL_STATIC);
    assert_eq!(to_int_array(ALL_STATIC), [2, 2]);

    let mixed_f2 = tuple![f2(Int::<1>), f2(5i32), f2(Int::<0>)];
    let f2_arr: [F2<int>; 3] = mixed_f2.to_array();
    assert_eq!(f2_arr, [f2(1i32), f2(5i32), f2(0i32)]);
    assert_eq!(from_array(f2_arr), tuple![f2(1i32), f2(5i32), f2(0i32)]);
}

#[test]
fn custom_leaf_without_default_round_trips() {
    const TAGS: [Tag; 3] = [Tag(1), Tag(2), Tag(3)];
    const TUP: ArrayTuple<Tag, 3> = from_array(TAGS);
    const BACK: [Tag; 3] = to_array(TUP);
    assert_eq!(TUP, tuple![Tag(1), Tag(2), Tag(3)]);
    assert_eq!(BACK, TAGS);

    let empty_tags: [Tag; 0] = Nil.to_array();
    assert_eq!(from_array(empty_tags), Nil);
}
