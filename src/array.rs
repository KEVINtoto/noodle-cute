//! Bidirectional `const` conversions between [`FlatTuple`] and fixed-length arrays `[T; N]`.
//!
//! Converts any [`FlatTuple`] whose leaves map into element type `T` into `[T; N]`
//! (checking `N == LEAVES` at compile time), and converts any `[T; N]` with `T: Leaf`
//! back into a homogeneous [`FlatTuple`] of length `N`.
//!
//! # Main Interfaces
//!
//! - [`ArrayLeaf`]: Leaf-to-element conversion (`T -> T`, `Int<N> -> int`, `F2<Int<N>> -> F2<int>`).
//! - [`ToArray`] / [`to_array`] / [`to_int_array`]: Converts a [`FlatTuple`] into `[T; N]`
//!   or `[int; N]`.
//! - [`ToFlatTuple`] / [`from_array`] / [`ArrayTuple`]: Converts `[T; N]` into its
//!   homogeneous [`FlatTuple`] representation (`Nil` for `N == 0`, `Til<T, ...>` for `N > 0`).
//! - [`FLAT_LEAVES_USIZE`]: Compile-time leaf count of an [`Item`] as `usize`.
//!
//! # Usage
//!
//! ```
//! # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
//! # #![allow(incomplete_features)]
//! use noodle_cute::array::{ArrayTuple, ToArray, ToFlatTuple, from_array, to_array, to_int_array};
//! use noodle_cute::integer::{Int, int};
//! use noodle_cute::int_tuple;
//!
//! // Mixed static/dynamic integer flat tuple -> [int; N]
//! let mixed = int_tuple![Int::<4>, 8i32, Int::<16>];
//! let arr: [int; 3] = to_array(mixed);
//! assert_eq!(arr, [4, 8, 16]);
//! assert_eq!(to_int_array(mixed), [4, 8, 16]);
//!
//! // Fixed-length array -> homogeneous FlatTuple -> fixed-length array
//! const T: ArrayTuple<int, 3> = from_array([10, 20, 30]);
//! assert_eq!(T, int_tuple![10i32, 20i32, 30i32]);
//! assert_eq!(T.to_array(), [10, 20, 30]);
//! assert_eq!([10, 20, 30].to_flat_tuple(), T);
//! ```
//!
//! # Notes
//!
//! - All conversions are `const` and `#![no_std]` with no `Default` bound on `T`.
//! - Mismatched array lengths and non-flat (nested) tuples are rejected at compile time:
//!
//! ```compile_fail,E0277
//! # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
//! # #![allow(incomplete_features)]
//! use noodle_cute::array::to_array;
//! use noodle_cute::int_tuple;
//!
//! let _: [i32; 3] = to_array(int_tuple![1i32, 2i32]);
//! ```
//!
//! ```compile_fail,E0271
//! # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
//! # #![allow(incomplete_features)]
//! use noodle_cute::array::to_array;
//! use noodle_cute::int_tuple;
//!
//! let _: [i32; 2] = to_array(int_tuple![(1i32, 2i32)]);
//! ```

use crate::True;
use crate::f2::{F2, F2Scalar};
use crate::integer::{Int, int};
use crate::tuple::{FlatTuple, Item, Leaf, Nil, Til};

/// Compile-time leaf count of `T` as `usize`.
pub const FLAT_LEAVES_USIZE<T: Item>: usize = T::LEAVES as usize;

/// Returns `true` when `N == 0` for `usize` const-generic recursion.
#[doc(hidden)]
pub const IS_ZERO_USIZE<const N: usize>: bool = N == 0;

/// Decrements a `usize` const generic saturating at `0`.
#[doc(hidden)]
pub const DEC_USIZE<const N: usize>: usize = N.saturating_sub(1);

/// Checks that target array length `N` equals flat tuple `F`'s leaf count.
#[doc(hidden)]
pub const ARRAY_LEN_MATCHES<F: Item, const N: usize>: bool = (F::LEAVES as usize) == N;

/// Compile-time guard enforcing `N == F::LEAVES` in [`ToArray`].
#[doc(hidden)]
pub const trait ValidArrayLen<const MATCH: bool> {}

const impl ValidArrayLen<true> for True {}

/// Converts a scalar [`Leaf`] into an array element of type `T`.
///
/// Implemented as the identity for every `T: Leaf`, plus narrowing conversions
/// from static [`Int<N>`] to [`int`] and from static [`F2<Int<N>>`] to [`F2<int>`].
pub const trait ArrayLeaf<T: Copy>: [const] Leaf {
    /// Converts `self` into element type `T`.
    fn into_array_elem(self) -> T;
}

const impl<T: [const] Leaf> ArrayLeaf<T> for T {
    fn into_array_elem(self) -> T {
        self
    }
}

const impl<const N: int> ArrayLeaf<int> for Int<N> {
    fn into_array_elem(self) -> int {
        N
    }
}

const impl<const N: int> ArrayLeaf<F2<int>> for F2<Int<N>>
where
    Int<N>: [const] F2Scalar,
{
    fn into_array_elem(self) -> F2<int> {
        F2::new(N)
    }
}

/// Writes the leaves of a [`FlatTuple`] into `out` starting at index `idx`.
#[doc(hidden)]
pub const trait FillArray<T: Copy, const N: usize>: [const] FlatTuple {
    fn fill_array(self, out: &mut [T; N], idx: usize);
}

const impl<T: Copy, const N: usize> FillArray<T, N> for Nil {
    fn fill_array(self, _: &mut [T; N], _: usize) {}
}

const impl<T: Copy, H, Tail, const N: usize> FillArray<T, N> for Til<H, Tail>
where
    H: [const] ArrayLeaf<T>,
    Tail: [const] FillArray<T, N>,
{
    fn fill_array(self, out: &mut [T; N], idx: usize) {
        out[idx] = self.0.into_array_elem();
        self.1.fill_array(out, idx + 1);
    }
}

/// Converts a [`FlatTuple`] with `N` leaves into a fixed-length array `[T; N]`.
#[diagnostic::on_unimplemented(
    message = "cannot convert `{Self}` into `[{T}; {N}]`",
    label = "expected a flat tuple with `{N}` leaves convertible to `{T}`",
    note = "flatten nested tuples with `Flatten::flatten` first and ensure the array length matches `LEAVES`"
)]
pub const trait ToArray<T: Copy, const N: usize>: [const] FlatTuple {
    /// Converts `self` into `[T; N]`, preserving leaf order.
    fn to_array(self) -> [T; N];
}

const impl<T: Copy> ToArray<T, 0> for Nil {
    fn to_array(self) -> [T; 0] {
        []
    }
}

const impl<T: Copy, H, Tail, const N: usize> ToArray<T, N> for Til<H, Tail>
where
    H: [const] ArrayLeaf<T>,
    Tail: [const] FillArray<T, N>,
    True: [const] ValidArrayLen<{ ARRAY_LEN_MATCHES::<Self, N> }>,
{
    fn to_array(self) -> [T; N] {
        let first = self.0.into_array_elem();
        let mut out = [first; N];
        self.1.fill_array(&mut out, 1);
        out
    }
}

/// Converts a [`FlatTuple`] with `N` leaves into a fixed-length array `[T; N]`.
pub const fn to_array<T: Copy, const N: usize, F>(tuple: F) -> [T; N]
where
    F: [const] ToArray<T, N>,
{
    tuple.to_array()
}

/// Converts an integer [`FlatTuple`] (mixing static [`Int<N>`] and runtime [`int`] leaves)
/// into `[int; FLAT_LEAVES_USIZE::<F>]`.
pub const fn to_int_array<F>(tuple: F) -> [int; FLAT_LEAVES_USIZE::<F>]
where
    F: [const] ToArray<int, { FLAT_LEAVES_USIZE::<F> }>,
{
    tuple.to_array()
}

/// Builds a homogeneous [`FlatTuple`] of `LEN` copies of `T` from an array slice starting at `idx`.
#[doc(hidden)]
pub const trait TupleOfLen<T: [const] Leaf, const IS_ZERO: bool, const LEN: usize> {
    type Output: [const] FlatTuple;

    fn from_array_at<const K: usize>(arr: &[T; K], idx: usize) -> Self::Output;
}

const impl<T: [const] Leaf, const LEN: usize> TupleOfLen<T, true, LEN> for () {
    type Output = Nil;

    fn from_array_at<const K: usize>(_: &[T; K], _: usize) -> Nil {
        Nil
    }
}

const impl<T: [const] Leaf, const LEN: usize> TupleOfLen<T, false, LEN> for ()
where
    (): [const] TupleOfLen<T, { IS_ZERO_USIZE::<{ DEC_USIZE::<LEN> }> }, { DEC_USIZE::<LEN> }>,
{
    type Output =
        Til<
            T,
            <() as TupleOfLen<
                T,
                { IS_ZERO_USIZE::<{ DEC_USIZE::<LEN> }> },
                { DEC_USIZE::<LEN> },
            >>::Output,
        >;

    fn from_array_at<const K: usize>(arr: &[T; K], idx: usize) -> Self::Output {
        Til(
            arr[idx],
            <() as TupleOfLen<
                T,
                { IS_ZERO_USIZE::<{ DEC_USIZE::<LEN> }> },
                { DEC_USIZE::<LEN> },
            >>::from_array_at(arr, idx + 1),
        )
    }
}

/// Converts a fixed-length array `[T; N]` into a homogeneous [`FlatTuple`] of length `N`.
pub const trait ToFlatTuple: Copy {
    /// Resulting homogeneous [`FlatTuple`] (`Nil` for `N == 0`, `Til<T, ...>` for `N > 0`).
    type Output: [const] FlatTuple;

    /// Converts `self` into a flat tuple, preserving element order.
    fn to_flat_tuple(self) -> Self::Output;
}

const impl<T: [const] Leaf, const N: usize> ToFlatTuple for [T; N]
where
    (): [const] TupleOfLen<T, { IS_ZERO_USIZE::<N> }, N>,
{
    type Output = <() as TupleOfLen<T, { IS_ZERO_USIZE::<N> }, N>>::Output;

    fn to_flat_tuple(self) -> Self::Output {
        <() as TupleOfLen<T, { IS_ZERO_USIZE::<N> }, N>>::from_array_at(&self, 0)
    }
}

/// Type alias for the homogeneous [`FlatTuple`] corresponding to `[T; N]`.
pub type ArrayTuple<T, const N: usize> = <[T; N] as ToFlatTuple>::Output;

/// Converts a fixed-length array `[T; N]` into its corresponding homogeneous [`FlatTuple`].
pub const fn from_array<T: [const] Leaf, const N: usize>(array: [T; N]) -> ArrayTuple<T, N>
where
    [T; N]: [const] ToFlatTuple,
{
    array.to_flat_tuple()
}
