//! Text, standalone SVG, and interactive HTML views of CuTe layouts and tensors.
//!
//! This standalone `no_std`-compatible visualization module lives under `tools/`
//! outside the core `noodle_cute` library crate and is included via
//! `#[path = "../tools/mod.rs"] mod visualization;` by examples and tests.
//!
//! # Main Interfaces
//!
//! - [`write_table`]: Tab-separated tables for rank-1 through rank-4 layouts and tensors.
//! - [`write_svg`] and [`write_svg_with_color`]: Standalone SVG grids for rank-1 and rank-2
//!   layouts and tensors (with optional cell coloring such as [`bank_color_32x`]).
//! - [`write_svg_inv`] and [`write_svg_tv`]: Inverse and thread–value tile SVGs using
//!   caller-supplied scratch slices.
//! - [`HtmlReport`]: Streaming, self-contained interactive HTML layout inspector.
//! - [`SvgOptions`] and [`VisualizationError`]: Rendering options and error reporting.
//!
//! # Notes
//!
//! - Layout cells show offsets and tensor cells show elements.
//! - All renderers write into [`core::fmt::Write`] and perform no I/O or heap allocation.
//! - Shapes, layout arithmetic, and tensor reads retain their usual contracts, including
//!   panics on invalid dynamic layouts or backing storage.

use core::fmt::{self, Display, Write};

use noodle_cute::basis::{AsTuple, BasisCombination, BasisPath, BasisTerm, BasisTuple};
use noodle_cute::f2::{F2, F2Scalar};
use noodle_cute::int_tuple;
use noodle_cute::integer::{Int, int, mul, uint};
use noodle_cute::layout::Layout;
use noodle_cute::shape::{IndexToCoord, Shape, crd2idx, idx2crd};
use noodle_cute::stride::{InnerProduct, Stride};
use noodle_cute::tensor::{Accessor, LinearOffset, Tensor};
use noodle_cute::tuple::{Nil, Til, Tuple};

mod html;
mod svg;

pub use html::HtmlReport;
pub use svg::{
    SvgOptions, bank_color_32x, write_svg, write_svg_inv, write_svg_tv, write_svg_with_color,
};

/// Errors in rendering geometry, tile mappings, or the output writer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VisualizationError {
    /// The input has a rank outside the renderer's supported range.
    UnsupportedRank(int),
    /// Tile extents must be positive.
    InvalidTile,
    /// SVG cell width must be positive.
    InvalidCellWidth,
    /// An SVG extent or tile area would overflow an `int`.
    GeometryOverflow,
    /// The inverse renderer needs at least this many scratch entries.
    ScratchTooSmall { required: uint },
    /// This domain index maps outside the requested tile.
    OutsideTile { index: int },
    /// The offset is a basis coordinate other than a flat pair.
    UnsupportedTileCoordinate,
    /// A color component exceeds 255.
    InvalidColor,
    /// The supplied writer rejected output.
    Write,
}

impl From<fmt::Error> for VisualizationError {
    fn from(_: fmt::Error) -> Self {
        Self::Write
    }
}

impl Display for VisualizationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedRank(rank) => write!(f, "cannot render a rank-{rank} input"),
            Self::InvalidTile => f.write_str("tile extents must be positive"),
            Self::InvalidCellWidth => f.write_str("SVG cell width must be positive"),
            Self::GeometryOverflow => f.write_str("rendered geometry exceeds int::MAX"),
            Self::ScratchTooSmall { required } => {
                write!(f, "inverse SVG requires {required} scratch entries")
            }
            Self::OutsideTile { index } => write!(f, "domain index {index} maps outside the tile"),
            Self::UnsupportedTileCoordinate => f.write_str("tile coordinates must be flat pairs"),
            Self::InvalidColor => f.write_str("SVG color components must be in 0..=255"),
            Self::Write => f.write_str("visualization writer rejected output"),
        }
    }
}

impl core::error::Error for VisualizationError {}

type Result<T = ()> = core::result::Result<T, VisualizationError>;

/// Top-level extents and the size of the first child in each hierarchical mode.
#[doc(hidden)]
pub struct Geometry {
    extents: [int; 4],
    groups: [int; 4],
}

trait ShapeModes: Shape {
    fn geometry(&self, extents: &mut [int], groups: &mut [int]);

    fn group(&self) -> int {
        1
    }
}

impl ShapeModes for Nil {
    fn geometry(&self, _: &mut [int], _: &mut [int]) {}
}

impl ShapeModes for int {
    fn geometry(&self, extents: &mut [int], _: &mut [int]) {
        extents[0] = self.size();
    }
}

impl<const N: int> ShapeModes for Int<N>
where
    Self: Shape,
{
    fn geometry(&self, extents: &mut [int], _: &mut [int]) {
        extents[0] = self.size();
    }
}

impl<H: ShapeModes, T: Tuple + ShapeModes> ShapeModes for Til<H, T> {
    fn geometry(&self, extents: &mut [int], groups: &mut [int]) {
        extents[0] = self.0.size();
        groups[0] = self.0.group();
        self.1.geometry(&mut extents[1..], &mut groups[1..]);
    }

    fn group(&self) -> int {
        if T::RANK > 0 { self.0.size().max(1) } else { 1 }
    }
}

impl Geometry {
    fn new<S: ShapeModes>(shape: &S, max_rank: int) -> Result<Self> {
        if !(1..=max_rank).contains(&S::RANK) {
            return Err(VisualizationError::UnsupportedRank(S::RANK));
        }
        let mut geometry = Self {
            extents: [1; 4],
            groups: [1; 4],
        };
        shape.geometry(&mut geometry.extents, &mut geometry.groups);
        Ok(geometry)
    }

    fn index(&self, row: int, col: int, k: int, p: int) -> int {
        let [m, n, depth, batches] = self.extents;
        crd2idx(
            int_tuple![row, col, k, p],
            &int_tuple![m, n, depth, batches],
        )
    }
}

/// An offset in a linear space, a flat basis space, or a hierarchical basis space.
#[doc(hidden)]
pub enum Address {
    Linear(int),
    Pair(int, int),
    Hierarchical,
}

/// Classifies an offset for visualization without changing its display value.
#[doc(hidden)]
pub trait VisualOffset: Copy + Display {
    fn address(self) -> Address;
}

impl VisualOffset for int {
    fn address(self) -> Address {
        Address::Linear(self)
    }
}

impl<const N: int> VisualOffset for Int<N> {
    fn address(self) -> Address {
        Address::Linear(N)
    }
}

impl<V: F2Scalar + Display> VisualOffset for F2<V> {
    fn address(self) -> Address {
        Address::Linear(self.linear_offset())
    }
}

impl VisualOffset for Nil {
    fn address(self) -> Address {
        Address::Linear(0)
    }
}

trait BasisTail {
    fn second(self) -> Option<int>;
}

impl BasisTail for Nil {
    fn second(self) -> Option<int> {
        Some(0)
    }
}

impl<I: VisualOffset> BasisTail for Til<I, Nil> {
    fn second(self) -> Option<int> {
        match self.0.address() {
            Address::Linear(value) => Some(value),
            _ => None,
        }
    }
}

impl<H, N, T> BasisTail for Til<H, Til<N, T>> {
    fn second(self) -> Option<int> {
        None
    }
}

impl<H: VisualOffset, T: Tuple + BasisTail> VisualOffset for Til<H, T>
where
    Self: Display,
{
    fn address(self) -> Address {
        match (self.0.address(), self.1.second()) {
            (Address::Linear(row), Some(col)) => Address::Pair(row, col),
            _ => Address::Hierarchical,
        }
    }
}

impl<V, P: BasisPath> VisualOffset for BasisTerm<V, P>
where
    Self: AsTuple + Display,
    <Self as AsTuple>::Output: VisualOffset,
{
    fn address(self) -> Address {
        self.as_tuple().address()
    }
}

impl<T: BasisTuple> VisualOffset for BasisCombination<T>
where
    Self: AsTuple + Display,
    <Self as AsTuple>::Output: VisualOffset,
{
    fn address(self) -> Address {
        if T::LEAVES == 0 {
            Address::Pair(0, 0)
        } else {
            self.as_tuple().address()
        }
    }
}

/// Common rendering input implemented by [`Layout`] and [`Tensor`].
#[doc(hidden)]
pub trait View {
    type Offset: VisualOffset;
    type Value: Display;
    const HAS_VALUES: bool;
    fn rank(&self) -> int;
    fn size(&self) -> int;
    fn geometry(&self, max_rank: int) -> Result<Geometry>;
    fn description(&self) -> &dyn Display;
    fn offset(&self, index: int) -> Self::Offset;
    fn value(&self, offset: Self::Offset) -> Self::Value;
}

type Coordinate<S> = <int as IndexToCoord<S>>::Output;
type Offset<S, D> = <Coordinate<S> as InnerProduct<D>>::Output;

impl<S, D> View for Layout<S, D>
where
    S: ShapeModes + Display,
    D: Stride<S> + Display,
    int: IndexToCoord<S>,
    Coordinate<S>: InnerProduct<D>,
    Offset<S, D>: VisualOffset,
{
    type Offset = Offset<S, D>;
    type Value = Self::Offset;
    const HAS_VALUES: bool = false;

    fn rank(&self) -> int {
        S::RANK
    }
    fn size(&self) -> int {
        self.size()
    }
    fn geometry(&self, max_rank: int) -> Result<Geometry> {
        Geometry::new(&self.shape, max_rank)
    }
    fn description(&self) -> &dyn Display {
        self
    }
    fn offset(&self, index: int) -> Self::Offset {
        self.call(index)
    }
    fn value(&self, offset: Self::Offset) -> Self::Value {
        offset
    }
}

impl<A, S, D> View for Tensor<A, Layout<S, D>>
where
    Layout<S, D>: View,
    A: Accessor<<Layout<S, D> as View>::Offset>,
    A::Item: Display,
{
    type Offset = <Layout<S, D> as View>::Offset;
    type Value = A::Item;
    const HAS_VALUES: bool = true;

    fn rank(&self) -> int {
        View::rank(&self.layout)
    }
    fn size(&self) -> int {
        View::size(&self.layout)
    }
    fn geometry(&self, max_rank: int) -> Result<Geometry> {
        self.layout.geometry(max_rank)
    }
    fn description(&self) -> &dyn Display {
        self.layout.description()
    }
    fn offset(&self, index: int) -> Self::Offset {
        self.layout.offset(index)
    }
    fn value(&self, offset: Self::Offset) -> Self::Value {
        self.accessor.load(offset)
    }
}

struct Tile {
    rows: int,
    cols: int,
    area: int,
}

impl Tile {
    fn new((rows, cols): (int, int)) -> Result<Self> {
        if rows <= 0 || cols <= 0 {
            return Err(VisualizationError::InvalidTile);
        }
        if rows > int::MAX / cols {
            return Err(VisualizationError::GeometryOverflow);
        }
        Ok(Self {
            rows,
            cols,
            area: mul(rows, cols),
        })
    }

    fn coord(&self, index: int, address: Address) -> Result<(int, int)> {
        let (row, col) = match address {
            Address::Linear(offset) if (0..self.area).contains(&offset) => {
                let Til(row, Til(col, Nil)) = idx2crd(offset, &int_tuple![self.rows, self.cols]);
                (row, col)
            }
            Address::Pair(row, col)
                if (0..self.rows).contains(&row) && (0..self.cols).contains(&col) =>
            {
                (row, col)
            }
            Address::Hierarchical => return Err(VisualizationError::UnsupportedTileCoordinate),
            _ => return Err(VisualizationError::OutsideTile { index }),
        };
        Ok((row, col))
    }

    fn index(&self, row: int, col: int) -> usize {
        crd2idx(int_tuple![row, col], &int_tuple![self.rows, self.cols]) as usize
    }
}

fn tv_geometry<V: View>(view: &V) -> Result<Geometry> {
    if view.rank() != 2 {
        return Err(VisualizationError::UnsupportedRank(view.rank()));
    }
    view.geometry(2)
}

/// Writes a tab-separated table. Rank-one inputs occupy one row. Ranks three
/// and four are written as successive rank-two slices with coordinate labels.
/// When `show_layout` is true, writes the shape and stride before the table.
pub fn write_table<V: View>(out: &mut impl Write, view: &V, show_layout: bool) -> Result {
    let geometry = view.geometry(4)?;
    if show_layout {
        writeln!(out, "{}", view.description())?;
    }
    if view.size() == 0 {
        return Ok(());
    }
    let [mut rows, mut cols, depth, batches] = geometry.extents;
    if view.rank() == 1 {
        (rows, cols) = (1, rows);
    }
    for p in 0..batches {
        for k in 0..depth {
            match view.rank() {
                3 => writeln!(out, "k = {k}")?,
                4 => writeln!(out, "k = {k}, p = {p}")?,
                _ => (),
            }
            for row in 0..rows {
                for col in 0..cols {
                    if col > 0 {
                        out.write_char('\t')?;
                    }
                    let index = if view.rank() == 1 {
                        col
                    } else {
                        geometry.index(row, col, k, p)
                    };
                    write!(out, "{}", view.value(view.offset(index)))?;
                }
                out.write_char('\n')?;
            }
        }
    }
    Ok(())
}
