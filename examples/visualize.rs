//! Generate interactive and static views from typed CuTe layouts.

#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    const_trait_impl
)]
#![allow(incomplete_features)]

use std::error::Error;
use std::io::{self, Write};
use std::path::PathBuf;

use noodle_cute::algorithm::atom::{CopyAtom, UniversalCopy, make_tiled_copy};
use noodle_cute::f2::f2;
use noodle_cute::integer::{Int, int};
use noodle_cute::layout::Layout;
use noodle_cute::tensor::Tensor;
use noodle_cute::{int_tuple, tuple};

#[allow(dead_code, unused_imports)]
#[path = "../tools/mod.rs"]
mod visualization;

use visualization::{
    HtmlReport, SvgOptions, bank_color_32x, write_svg_inv, write_svg_tv, write_svg_with_color,
    write_table,
};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let Some(output) = args.next().filter(|_| args.next().is_none()) else {
        return Err("usage: visualize <output-directory>".into());
    };
    let output = PathBuf::from(output);
    std::fs::create_dir_all(&output)?;

    let shape = int_tuple![4, 4];
    let column_major = Layout::new(shape, int_tuple![1, 4]);
    let row_major = Layout::new(shape, int_tuple![4, 1]);
    let blocked = Layout::new(int_tuple![(2, 2), (2, 2)], int_tuple![(1, 4), (2, 8)]);
    let swizzled = Layout::new(shape, tuple![f2(1), f2(5)]);
    let broadcast = Layout::new(shape, int_tuple![0, 4]);
    let sparse = Layout::new(int_tuple![2, 2], int_tuple![1, 1_000_000]);
    let slices = Layout::from_shape(int_tuple![4, 4, 2, 2]);
    let values: [int; 16] = core::array::from_fn(|i| (i as int) * 10);
    let tensor = Tensor::from_slice(&values, column_major);

    let copy = make_tiled_copy(
        CopyAtom::<UniversalCopy<int>, int>::new(),
        Layout::from_shape(int_tuple![Int::<4>, Int::<8>]),
        Layout::from_shape(int_tuple![Int::<4>, Int::<1>]),
    );
    let mma_c = Layout::new(int_tuple![(4, 8), (2, 2)], int_tuple![(32, 1), (16, 8)]);
    let tile = (16, 8);

    let mut text = String::new();
    write_table(&mut text, &tensor, true)?;
    io::stdout().lock().write_all(text.as_bytes())?;

    let mut html = String::new();
    let mut report = HtmlReport::new(&mut html)?;
    report.add_layout("Column-major 4×4", &column_major)?;
    report.add_layout("Row-major 4×4", &row_major)?;
    report.add_layout("Blocked 4×4", &blocked)?;
    report.add_layout("F2 swizzle 4×4", &swizzled)?;
    report.add_layout("Broadcast with holes", &broadcast)?;
    report.add_layout("Sparse offsets", &sparse)?;
    report.add_layout("Four-dimensional slices", &slices)?;
    report.add_tensor("Tensor values", &tensor)?;
    report.add_tv("Tiled COPY 16×8", &copy.layout_tv, tile)?;
    report.add_tv("SM80 MMA C tile 16×8", &mma_c, tile)?;
    report.finish()?;
    std::fs::write(output.join("index.html"), html)?;

    let mut svg = String::new();
    let options = SvgOptions::default();
    write_svg_with_color(&mut svg, &column_major, options, bank_color_32x)?;
    std::fs::write(output.join("layout.svg"), &svg)?;
    svg.clear();
    write_svg_with_color(&mut svg, &swizzled, options, bank_color_32x)?;
    std::fs::write(output.join("swizzle.svg"), &svg)?;
    svg.clear();
    write_svg_inv(&mut svg, &broadcast, (4, 4), &mut [None; 16], options)?;
    std::fs::write(output.join("inverse.svg"), &svg)?;
    svg.clear();
    write_svg_tv(&mut svg, &copy.layout_tv, tile, &mut [None; 128], options)?;
    std::fs::write(output.join("threads.svg"), &svg)?;
    Ok(())
}
