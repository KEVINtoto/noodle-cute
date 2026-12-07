//! Standalone SVG grid renderers.

use core::fmt::{self, Display, Write};

use noodle_cute::int_tuple;
use noodle_cute::integer::{add, floor_rem, int, mul, sub, uint};
use noodle_cute::shape::idx2crd;
use noodle_cute::tensor::LinearOffset;
use noodle_cute::tuple::{Nil, Til};

use super::{Result, Tile, View, VisualOffset, VisualizationError, tv_geometry};

const CELL_HEIGHT: int = 24;
const MARGIN: int = 36;
const WHITE: [uint; 3] = [255, 255, 255];
const THREAD_COLORS: [[uint; 3]; 8] = [
    [175, 175, 255],
    [175, 255, 175],
    [255, 255, 175],
    [255, 175, 175],
    [210, 210, 255],
    [210, 255, 210],
    [255, 255, 210],
    [255, 210, 210],
];

// The spectrum used by PyCuTe's bank_color_32x.
const BANK_COLORS: [[uint; 3]; 32] = [
    [255, 128, 128],
    [255, 151, 128],
    [255, 175, 128],
    [255, 199, 128],
    [255, 223, 128],
    [255, 247, 128],
    [239, 255, 128],
    [215, 255, 128],
    [191, 255, 128],
    [167, 255, 128],
    [143, 255, 128],
    [128, 255, 135],
    [128, 255, 159],
    [128, 255, 183],
    [128, 255, 207],
    [128, 255, 231],
    [128, 255, 255],
    [128, 231, 255],
    [128, 207, 255],
    [128, 183, 255],
    [128, 159, 255],
    [128, 135, 255],
    [143, 128, 255],
    [167, 128, 255],
    [191, 128, 255],
    [215, 128, 255],
    [239, 128, 255],
    [255, 128, 247],
    [255, 128, 223],
    [255, 128, 199],
    [255, 128, 175],
    [255, 128, 151],
];

/// PyCuTe's 32-color spectrum indexed by the offset modulo 32.
/// Colors group element offsets independently of device-specific bank behavior.
pub fn bank_color_32x(offset: impl LinearOffset) -> [uint; 3] {
    BANK_COLORS[floor_rem(offset.linear_offset(), 32) as usize]
}

/// Geometry options for standalone SVG output.
#[derive(Clone, Copy, Debug)]
pub struct SvgOptions {
    /// Width of one grid cell in pixels. Defaults to 48.
    pub cell_width: int,
}

impl Default for SvgOptions {
    fn default() -> Self {
        Self { cell_width: 48 }
    }
}

struct XmlText<'a, W>(&'a mut W);

impl<W: Write> Write for XmlText<'_, W> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for ch in text.chars() {
            match ch {
                '&' => self.0.write_str("&amp;")?,
                '<' => self.0.write_str("&lt;")?,
                '>' => self.0.write_str("&gt;")?,
                '\n' | '\r' | '\t' => self.0.write_char(' ')?,
                '\0'..='\x1f' | '\u{fffe}' | '\u{ffff}' => self.0.write_char('\u{fffd}')?,
                _ => self.0.write_char(ch)?,
            }
        }
        Ok(())
    }
}

struct Grid {
    rows: int,
    cols: int,
    cell_width: int,
}

impl Grid {
    fn new(rows: int, cols: int, options: SvgOptions) -> Result<Self> {
        let cell_width = options.cell_width;
        if cell_width <= 0 {
            return Err(VisualizationError::InvalidCellWidth);
        }
        if cols > sub(int::MAX, MARGIN) / cell_width || rows > sub(int::MAX, MARGIN) / CELL_HEIGHT {
            return Err(VisualizationError::GeometryOverflow);
        }
        Ok(Self {
            rows,
            cols,
            cell_width,
        })
    }

    fn begin(&self, out: &mut impl Write) -> Result {
        let width = add(MARGIN, mul(self.cols, self.cell_width));
        let height = add(MARGIN, mul(self.rows, CELL_HEIGHT));
        write!(
            out,
            r##"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}"><g font-family="monospace" font-size="11" text-anchor="middle" fill="#161a31">"##
        )?;
        for row in 0..self.rows {
            let y = add(add(MARGIN, mul(row, CELL_HEIGHT)), CELL_HEIGHT / 2);
            label(out, MARGIN / 2, y, row)?;
        }
        for col in 0..self.cols {
            let x = add(add(MARGIN, mul(col, self.cell_width)), self.cell_width / 2);
            label(out, x, MARGIN / 2, col)?;
        }
        Ok(())
    }

    fn cell(
        &self,
        out: &mut impl Write,
        row: int,
        col: int,
        color: [uint; 3],
        first: Option<fmt::Arguments<'_>>,
        second: Option<fmt::Arguments<'_>>,
    ) -> Result {
        let [r, g, b] = color;
        if r > 255 || g > 255 || b > 255 {
            return Err(VisualizationError::InvalidColor);
        }
        let x = add(MARGIN, mul(col, self.cell_width));
        let y = add(MARGIN, mul(row, CELL_HEIGHT));
        let w = self.cell_width;
        write!(
            out,
            r##"<g data-row="{row}" data-col="{col}"><rect x="{x}" y="{y}" width="{w}" height="{CELL_HEIGHT}" fill="rgb({r},{g},{b})" stroke="#a4aabd"/>"##
        )?;
        let center_x = add(x, w / 2);
        if let Some(first) = first {
            let first_y = if second.is_some() { 6 } else { CELL_HEIGHT / 2 };
            label(out, center_x, add(y, first_y), first)?;
        }
        if let Some(second) = second {
            label(out, center_x, add(y, 17), second)?;
        }
        out.write_str("</g>")?;
        Ok(())
    }
}

fn label(out: &mut impl Write, x: int, y: int, value: impl Display) -> Result {
    write!(out, r#"<text x="{x}" y="{y}" dy="0.35em">"#)?;
    write!(XmlText(out), "{value}")?;
    out.write_str("</text>")?;
    Ok(())
}

fn end(out: &mut impl Write) -> Result {
    out.write_str("</g></svg>\n")?;
    Ok(())
}

/// Writes a rank-one or rank-two layout or tensor with white cells.
pub fn write_svg<V: View>(out: &mut impl Write, view: &V, options: SvgOptions) -> Result {
    write_svg_with_color(out, view, options, |_| WHITE)
}

/// Writes a rank-one or rank-two layout or tensor. The color callback receives
/// each layout offset, including when the displayed label is a tensor element.
pub fn write_svg_with_color<V: View>(
    out: &mut impl Write,
    view: &V,
    options: SvgOptions,
    color: impl Fn(V::Offset) -> [uint; 3],
) -> Result {
    let geometry = view.geometry(2)?;
    let [m, n, _, _] = geometry.extents;
    let (rows, cols) = if view.rank() == 1 { (1, m) } else { (m, n) };
    let grid = Grid::new(rows, cols, options)?;
    grid.begin(out)?;
    for row in 0..rows {
        for col in 0..cols {
            let index = if view.rank() == 1 {
                col
            } else {
                geometry.index(row, col, 0, 0)
            };
            let offset = view.offset(index);
            grid.cell(
                out,
                row,
                col,
                color(offset),
                Some(format_args!("{}", view.value(offset))),
                None,
            )?;
        }
    }
    end(out)
}

fn fill_inverse<'a, V: View>(
    view: &V,
    tile: &Tile,
    scratch: &'a mut [Option<int>],
) -> Result<&'a [Option<int>]> {
    let cells =
        scratch
            .get_mut(..tile.area as usize)
            .ok_or(VisualizationError::ScratchTooSmall {
                required: tile.area as uint,
            })?;
    cells.fill(None);
    for index in 0..view.size() {
        let (row, col) = tile.coord(index, view.offset(index).address())?;
        cells[tile.index(row, col)].get_or_insert(index);
    }
    Ok(cells)
}

/// Writes the domain index that lands at each position of an explicit tile.
/// Offsets fold into the tile in CuTe's first-mode-fastest order. Collisions
/// keep the least index. Scratch holds one entry per destination cell.
pub fn write_svg_inv<V: View>(
    out: &mut impl Write,
    layout: &V,
    tile: (int, int),
    scratch: &mut [Option<int>],
    options: SvgOptions,
) -> Result {
    let tile = Tile::new(tile)?;
    let grid = Grid::new(tile.rows, tile.cols, options)?;
    let cells = fill_inverse(layout, &tile, scratch)?;
    grid.begin(out)?;
    for row in 0..tile.rows {
        for col in 0..tile.cols {
            match cells[tile.index(row, col)] {
                Some(index) => {
                    grid.cell(out, row, col, WHITE, Some(format_args!("{index}")), None)?
                }
                None => grid.cell(out, row, col, WHITE, None, None)?,
            }
        }
    }
    end(out)
}

/// Writes a rank-two thread–value layout using two lines per populated cell.
/// The tile and scratch buffer follow [`write_svg_inv`].
pub fn write_svg_tv<V: View>(
    out: &mut impl Write,
    layout: &V,
    tile: (int, int),
    scratch: &mut [Option<int>],
    options: SvgOptions,
) -> Result {
    let [threads, values, _, _] = tv_geometry(layout)?.extents;
    let tile = Tile::new(tile)?;
    let grid = Grid::new(tile.rows, tile.cols, options)?;
    let cells = fill_inverse(layout, &tile, scratch)?;
    grid.begin(out)?;
    for row in 0..tile.rows {
        for col in 0..tile.cols {
            match cells[tile.index(row, col)] {
                Some(index) => {
                    let Til(tid, Til(vid, Nil)) = idx2crd(index, &int_tuple![threads, values]);
                    let color = THREAD_COLORS[floor_rem(tid, 8) as usize];
                    grid.cell(
                        out,
                        row,
                        col,
                        color,
                        Some(format_args!("T{tid}")),
                        Some(format_args!("V{vid}")),
                    )?;
                }
                None => grid.cell(out, row, col, WHITE, None, None)?,
            }
        }
    }
    end(out)
}
