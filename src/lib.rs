//! Exact hierarchical layout and tensor algebra in Rust (`no_std`).
//!
//! The crate is organized in layers from arithmetic primitives through
//! hierarchical layout algebra and tensor algorithms:
//!
//! - [`integer`]: Static ([`Int<N>`](integer::Int)) and dynamic ([`int`])
//!   signed integers, `const` comparisons, three-valued static predicates, and arithmetic.
//! - [`mod@f2`]: Static and dynamic binary polynomials ([`F2`]) with XOR,
//!   carry-less multiplication, and polynomial division ([`f2!`]).
//! - [`mod@tuple`], [`mod@slice`], and [`mod@array`]: Hierarchical tuples ([`Tuple`],
//!   [`Nil`]), structural congruence, mode indexing/slicing, restructuring,
//!   synchronized multi-tree leaf traversal, and product reductions
//!   ([`tuple!`], [`int_tuple!`], [`mode!`], [`walk_mode!`]). Python-style slice
//!   specifications ([`Slice`](slice::Slice), [`Bound`](slice::Bound)) support
//!   `const` dimension resolution ([`slice!`], [`slices!`]). [`mod@array`] provides
//!   bidirectional `const` conversions between [`FlatTuple`](tuple::FlatTuple) and
//!   fixed-length arrays (`[T; N]`).
//! - [`basis`]: Sparse, path-sorted coordinate tuples and basis vectors
//!   ([`Basis`](basis::Basis), [`BasisTerm`],
//!   [`BasisCombination`]) with linear arithmetic, zero-padded
//!   equality, colexicographical ordering, and tuple conversions
//!   ([`e!`], [`basis_tuple!`]).
//! - [`shape`]: Non-negative tensor shapes ([`Shape`]), partial-order
//!   compatibility and lattice operations ([`Compatible`](shape::Compatible),
//!   [`CommonRefinement`](shape::CommonRefinement), [`CommonCoarsening`](shape::CommonCoarsening)),
//!   colexicographical coordinate-index conversions ([`crd2idx`](shape::crd2idx),
//!   [`idx2crd`](shape::idx2crd)), bounds checks ([`in_bounds`](shape::in_bounds)), and
//!   iteration ([`coordinates`](shape::coordinates)).
//! - [`stride`]: Congruent integer, F2, and basis strides ([`Stride`],
//!   [`StrideScalar`](stride::StrideScalar)), leaf scaling and accumulation
//!   ([`StrideMul`](stride::StrideMul), [`Accumulate`](stride::Accumulate),
//!   [`ScaleStride`](stride::ScaleStride)), [`inner_product`](stride::inner_product),
//!   [`prefix_product`](stride::prefix_product), and codomain analysis
//!   ([`CodomainProfile`](stride::CodomainProfile), [`coshape`](stride::coshape)).
//! - [`layout`]: Hierarchical [`Layout`] mapping coordinates to offsets,
//!   mode indexing/slicing, tiler conversion ([`tiler_to_layout`](layout::tiler_to_layout)),
//!   ordered compact layouts ([`make_ordered_layout`](layout::make_ordered_layout),
//!   [`make_layout_like`](layout::make_layout_like)), rational element recasting
//!   ([`recast`](layout::recast())), and [`make_layout!`].
//! - [`algebra`] and [`mod@swizzle`]: Layout algebra transformations including [`coalesce`](algebra::coalesce()),
//!   [`nullspace`](algebra::nullspace()), [`composition`](algebra::composition()),
//!   [`complement`](algebra::complement()), [`right_inverse`](algebra::right_inverse),
//!   [`left_inverse`](algebra::left_inverse), [`logical_divide`](algebra::logical_divide()),
//!   [`zipped_divide`](algebra::zipped_divide), [`logical_product`](algebra::logical_product()),
//!   [`blocked_product`](algebra::blocked_product), [`raked_product`](algebra::raked_product),
//!   [`greatest_common_domain`](algebra::greatest_common_domain()), and
//!   [`layout_add`](algebra::layout_add()). [`Swizzle`] applies a
//!   bit-field XOR permutation to offsets ([`swizzle!`]).
//! - [`tensor`]: CuTe [`Tensor`](tensor::Tensor) pairing an [`Accessor`](tensor::Accessor)
//!   with a [`Layout`], pure `no_std` accessors
//!   ([`SliceAccessor`](tensor::SliceAccessor), [`CellAccessor`](tensor::CellAccessor),
//!   [`ArrayEngine`](tensor::ArrayEngine), [`Ptr`](tensor::Ptr),
//!   [`ImplicitAccessor`](tensor::ImplicitAccessor),
//!   [`TransformAccessor`](tensor::TransformAccessor), and
//!   [`OutOfBoundsAccessor`](tensor::OutOfBoundsAccessor)), coordinate indexing/slicing,
//!   layout-algebra pass-through, [`domain_offset`](tensor::domain_offset), partitioning
//!   ([`inner_partition`](tensor::inner_partition), [`outer_partition`](tensor::outer_partition),
//!   [`local_tile`](tensor::local_tile), [`local_tile_proj`](tensor::local_tile_proj),
//!   [`local_partition`](tensor::local_partition),
//!   [`local_partition_proj`](tensor::local_partition_proj)),
//!   [`identity_tensor`](tensor::identity_tensor), [`make_tensor`](tensor::make_tensor), and
//!   owning constructors ([`make_owned_tensor`](tensor::make_owned_tensor),
//!   [`make_tensor_like`](tensor::make_tensor_like),
//!   [`make_fragment_like`](tensor::make_fragment_like)).
//! - [`algorithm`]: CuTe tensor algorithms and layout views including reference
//!   [`reference::copy`](algorithm::reference::copy) and [`gemm`](algorithm::gemm),
//!   layout-analyzed [`copy`](algorithm::copy()) and [`copy_plan`](algorithm::copy_plan),
//!   pure-safe element-wise operations ([`fill`](algorithm::fill), [`clear`](algorithm::clear),
//!   [`copy_if`](algorithm::copy_if), [`axpby`](algorithm::axpby),
//!   [`for_each`](algorithm::for_each), [`transform`](algorithm::transform),
//!   [`transform_into`](algorithm::transform_into),
//!   [`transform_zip`](algorithm::transform_zip)),
//!   Copy/MMA atoms and thread–value tilings ([`algorithm::atom`],
//!   [`copy_with`](algorithm::copy_with), [`copy_if_with`](algorithm::copy_if_with),
//!   [`gemm_mma`](algorithm::gemm_mma), [`gemm_fma`](algorithm::gemm_fma)),
//!   named mode rearrangement [`einfold`](algorithm::einfold()) ([`einfold!`]),
//!   explicit binary tensor contraction [`einsum`](algorithm::einsum()) ([`einsum!`]),
//!   and N-D convolution views [`im2col`](algorithm::im2col()),
//!   [`im2col_coord`](algorithm::im2col_coord), and [`im2col_padded`](algorithm::im2col_padded).
//!
//! # Main Root Interfaces
//!
//! - [`StaticValue`] and [`static_value`]: Zero-cost compile-time constant instantiation
//!   for strictly static types (`Int<N>`, `F2<Int<N>>`, tuples, canonical basis values,
//!   layouts, and swizzles), never implemented for runtime `int`.
//!
//! Host libraries validate their own descriptors and convert
//! them to [`Layout`] before dispatch. Device code consumes that
//! layout directly. Algebraic coordinates, extents, strides and relative offsets
//! share the signed [`int`] / [`Int<N>`](integer::Int) algebra.
//! Row-major indices, flattened leaf positions, page counts and swizzle mask inputs use [`uint`](integer::uint).
//!
//! # Examples
//!
//! ```
//! # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl, const_ops, const_cmp)]
//! # #![allow(incomplete_features)]
//! use noodle_cute::{basis::as_tuple, e, int_tuple, integer::Int, walk_mode};
//!
//! const SUM: Int<5> = Int::<2> + Int::<3>;
//! let t = int_tuple![SUM, (Int::<4>, 6i32)];
//! assert_eq!(walk_mode!(t, 1, 0), Int::<4>);
//! assert_eq!(as_tuple(Int::<2> * e![0] + 3i32 * e![1]), int_tuple![Int::<2>, 3i32]);
//! ```
//!
//! # Notes
//!
//! - `#![no_std]` crate requiring nightly Rust features for generic `const` arguments
//!   and `const` trait implementations.
//! - Arithmetic and algebraic operations expose one unified interface: invalid static
//!   operations fail at compile time, while invalid dynamic operations panic at runtime
//!   in both debug and release builds.

#![no_std]
#![feature(
    min_adt_const_params,
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    generic_const_items,
    trait_alias,
    const_trait_impl,
    const_ops,
    const_cmp,
    const_option_ops,
    unboxed_closures,
    fn_traits
)]
#![allow(incomplete_features)]

pub mod algebra;
pub mod algorithm;
pub mod array;
pub mod basis;
pub mod f2;
pub mod integer;
pub mod layout;
pub mod shape;
pub mod slice;
pub mod stride;
pub mod swizzle;
pub mod tensor;
pub mod tuple;

/// A compile-time boolean true type.
pub struct True;

/// A value fully determined by its type.
///
/// Implemented only for zero-sized compile-time constant types (never for runtime
/// [`int`] or dynamic wrappers), providing both a strict compile-time
/// staticness bound and zero-cost constant instantiation from type aliases or
/// associated types.
///
/// # Examples
///
/// ```
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodle_cute::{
///     StaticValue, int_tuple,
///     integer::Int,
///     layout::Layout,
///     static_value,
///     tuple::{Nil, Til},
/// };
///
/// type StaticTile = Layout<
///     Til<Int<4>, Til<Int<8>, Nil>>,
///     Til<Int<1>, Til<Int<4>, Nil>>,
/// >;
/// const TILE: StaticTile = StaticTile::VALUE;
/// assert_eq!(
///     TILE,
///     Layout::new(int_tuple![Int::<4>, Int::<8>], int_tuple![Int::<1>, Int::<4>])
/// );
/// assert_eq!(static_value::<Int<7>>(), Int::<7>);
/// ```
///
/// Dynamic [`int`] values never implement `StaticValue`:
///
/// ```compile_fail,E0277
/// # #![feature(const_trait_impl)]
/// use noodle_cute::StaticValue;
/// let _ = <i32 as StaticValue>::VALUE;
/// ```
///
/// Invalid static layouts and swizzles cannot be instantiated via `StaticValue`:
///
/// ```compile_fail,E0277
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodle_cute::{StaticValue, integer::Int, layout::Layout};
/// let _ = <Layout<Int<-1>, Int<1>> as StaticValue>::VALUE;
/// ```
///
/// ```compile_fail,E0277
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodle_cute::{StaticValue, swizzle::StaticSwizzle};
/// let _ = <StaticSwizzle<3, 0, -2> as StaticValue>::VALUE;
/// ```
///
/// Negative `F2` values and non-canonical (unsorted) `BasisCombination` types are also rejected:
///
/// ```compile_fail,E0277
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodle_cute::{StaticValue, f2::StaticF2};
/// let _ = <StaticF2<-1> as StaticValue>::VALUE;
/// ```
///
/// ```compile_fail,E0277
/// # #![feature(min_generic_const_args, generic_const_args, macroless_generic_const_args, generic_const_items, const_trait_impl)]
/// # #![allow(incomplete_features)]
/// use noodle_cute::{
///     StaticValue,
///     basis::{Basis, BasisCombination},
///     mode,
///     tuple::{Nil, Til},
/// };
/// type Unsorted = BasisCombination<Til<Basis<mode![1]>, Til<Basis<mode![0]>, Nil>>>;
/// let _ = <Unsorted as StaticValue>::VALUE;
/// ```
#[diagnostic::on_unimplemented(
    message = "type `{Self}` does not determine a constant value",
    label = "runtime values cannot be read through StaticValue",
    note = "use static Int<N> leaves for type-determined constants; dynamic `int` values cannot implement StaticValue"
)]
pub const trait StaticValue: Copy {
    /// The unique constant value encoded by `Self`.
    const VALUE: Self;
}

/// Instantiates the unique constant value encoded by a [`StaticValue`] type `T`.
pub const fn static_value<T: StaticValue>() -> T {
    T::VALUE
}

use basis::{BasisCoeff, BasisCombination, BasisPath, BasisTerm, CanonicalBasisTuple};
use f2::{F2, ValidF2Value};
use integer::{IS_NON_NEG, Int, int};
use layout::Layout;
use shape::Shape;
use stride::Stride;
use swizzle::{SWIZZLE_VALID, Swizzle, ValidSwizzle};
use tuple::{Nil, Til, Tuple};

const impl<const N: int> StaticValue for Int<N> {
    const VALUE: Self = Int;
}

const impl<const N: int> StaticValue for F2<Int<N>>
where
    True: ValidF2Value<{ IS_NON_NEG::<N> }>,
{
    const VALUE: Self = Self(Int);
}

const impl StaticValue for Nil {
    const VALUE: Self = Nil;
}

const impl StaticValue for core::ops::RangeFull {
    const VALUE: Self = ..;
}

const impl<H: StaticValue, T: Tuple + StaticValue> StaticValue for Til<H, T> {
    const VALUE: Self = Til(H::VALUE, T::VALUE);
}

const impl<V: BasisCoeff + StaticValue, P: BasisPath> StaticValue for BasisTerm<V, P> {
    const VALUE: Self = Self::new(V::VALUE);
}

const impl<T: CanonicalBasisTuple + StaticValue> StaticValue for BasisCombination<T> {
    const VALUE: Self = Self(T::VALUE);
}

const impl<S: Shape + StaticValue, D: Stride<S> + StaticValue> StaticValue for Layout<S, D> {
    const VALUE: Self = Layout {
        shape: S::VALUE,
        stride: D::VALUE,
    };
}

const impl<const B: int, const M: int, const S: int> StaticValue for Swizzle<Int<B>, Int<M>, Int<S>>
where
    True: ValidSwizzle<{ SWIZZLE_VALID::<Int<B>, Int<M>, Int<S>> }>,
{
    const VALUE: Self = Self {
        bits: Int,
        base: Int,
        shift: Int,
    };
}
