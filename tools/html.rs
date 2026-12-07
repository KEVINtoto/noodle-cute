//! Streaming, self-contained reports. The browser consumes evaluated mappings.

use core::fmt::{self, Display, Write};

use noodle_cute::integer::int;
use noodle_cute::layout::Layout;
use noodle_cute::tensor::Tensor;

use super::{Address, Geometry, Result, Tile, View, VisualOffset, tv_geometry};

struct JsonText<'a, W>(&'a mut W);

impl<W: Write> Write for JsonText<'_, W> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        for ch in text.chars() {
            match ch {
                '"' => self.0.write_str("\\\"")?,
                '\\' => self.0.write_str("\\\\")?,
                '<' => self.0.write_str("\\u003c")?,
                '>' => self.0.write_str("\\u003e")?,
                c @ '\0'..='\x1f' => write!(self.0, "\\u{:04x}", c as u32)?,
                _ => self.0.write_char(ch)?,
            }
        }
        Ok(())
    }
}

fn json_string(out: &mut impl Write, value: impl Display) -> Result {
    out.write_char('"')?;
    write!(JsonText(out), "{value}")?;
    out.write_char('"')?;
    Ok(())
}

/// Streams named CuTe datasets into a self-contained interactive HTML document.
///
/// Start a report with [`Self::new`], add any number of datasets, and call
/// [`Self::finish`] to close it. Use a fresh writer for each report. Output is
/// streamed, so a writer error may leave a partial document.
///
/// ```ignore
/// #[path = "../tools/mod.rs"]
/// mod visualization;
///
/// use noodle_cute::{int_tuple, layout::Layout};
/// use visualization::{HtmlReport, VisualizationError};
///
/// let layout = Layout::new(int_tuple![2, 3], int_tuple![1, 2]);
/// let mut html = String::new();
/// let mut report = HtmlReport::new(&mut html)?;
/// report.add_layout("Column-major", &layout)?;
/// report.finish()?;
/// # Ok::<(), VisualizationError>(())
/// ```
pub struct HtmlReport<'a, W: Write> {
    out: &'a mut W,
    has_dataset: bool,
}

impl<'a, W: Write> HtmlReport<'a, W> {
    /// Writes the header and starts an empty report.
    pub fn new(out: &'a mut W) -> Result<Self> {
        out.write_str("<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width, initial-scale=1\"><title>CuTe Layout Inspector</title><style>")?;
        out.write_str(include_str!("report.css"))?;
        out.write_str("</style></head>")?;
        out.write_str(include_str!("report.html"))?;
        out.write_str("<script type=\"application/json\" id=\"datasets\">[")?;
        Ok(Self {
            out,
            has_dataset: false,
        })
    }

    /// Adds a rank-one through rank-four layout.
    pub fn add_layout<S, D>(&mut self, name: &str, layout: &Layout<S, D>) -> Result
    where
        Layout<S, D>: View,
    {
        self.add(name, layout, layout.geometry(4)?, None)
    }

    /// Adds a rank-one through rank-four tensor, including its element labels.
    pub fn add_tensor<A, S, D>(&mut self, name: &str, tensor: &Tensor<A, Layout<S, D>>) -> Result
    where
        Tensor<A, Layout<S, D>>: View,
    {
        self.add(name, tensor, tensor.geometry(4)?, None)
    }

    /// Adds a rank-two thread–value map into the given tile.
    ///
    /// All destinations are checked before the dataset is appended.
    pub fn add_tv<S, D>(&mut self, name: &str, layout: &Layout<S, D>, tile: (int, int)) -> Result
    where
        Layout<S, D>: View,
    {
        let geometry = tv_geometry(layout)?;
        let tile = Tile::new(tile)?;
        for index in 0..View::size(layout) {
            tile.coord(index, layout.offset(index).address())?;
        }
        self.add(name, layout, geometry, Some(tile))
    }

    fn add<V: View>(
        &mut self,
        name: &str,
        view: &V,
        geometry: Geometry,
        tile: Option<Tile>,
    ) -> Result {
        let out = &mut *self.out;
        if self.has_dataset {
            out.write_char(',')?;
        }
        out.write_str("{\"name\":")?;
        json_string(out, name)?;
        out.write_str(",\"layout\":")?;
        json_string(out, view.description())?;
        write!(
            out,
            ",\"rank\":{},\"extents\":{:?},\"groups\":{:?}",
            view.rank(),
            geometry.extents,
            geometry.groups,
        )?;
        if let Some(tile) = &tile {
            write!(out, ",\"tile\":[{},{}]", tile.rows, tile.cols)?;
        }
        out.write_str(",\"cells\":[")?;
        for index in 0..view.size() {
            if index > 0 {
                out.write_char(',')?;
            }
            let offset = view.offset(index);
            out.write_char('[')?;
            if let Some(tile) = &tile {
                let (row, col) = tile.coord(index, offset.address())?;
                write!(out, "[{row},{col}]")?;
            } else {
                match offset.address() {
                    Address::Linear(address) => write!(out, "{address}")?,
                    Address::Pair(row, col) => write!(out, "[{row},{col}]")?,
                    Address::Hierarchical => json_string(out, offset)?,
                }
            }
            if V::HAS_VALUES {
                out.write_char(',')?;
                json_string(out, view.value(offset))?;
            }
            out.write_char(']')?;
        }
        out.write_str("]}")?;
        self.has_dataset = true;
        Ok(())
    }

    /// Closes the data stream and appends the embedded viewer.
    pub fn finish(self) -> Result {
        self.out.write_str("]</script><script>")?;
        self.out.write_str(include_str!("report.js"))?;
        self.out.write_str("</script></body></html>\n")?;
        Ok(())
    }
}
