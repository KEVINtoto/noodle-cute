#![feature(
    min_generic_const_args,
    generic_const_args,
    macroless_generic_const_args,
    const_trait_impl
)]
#![allow(incomplete_features)]

use noodle_cute::f2::f2;
use noodle_cute::layout::Layout;
use noodle_cute::tensor::Tensor;
use noodle_cute::{e, int_tuple, tuple};

#[path = "../tools/mod.rs"]
mod visualization;

use visualization::{
    HtmlReport, SvgOptions, VisualizationError, bank_color_32x, write_svg, write_svg_inv,
    write_svg_tv, write_svg_with_color, write_table,
};

#[test]
fn tables_follow_logical_axes_and_show_tensor_values() {
    let layout = Layout::new(int_tuple![(2, 2), 2], int_tuple![(1, 2), 4]);
    let mut text = String::new();
    write_table(&mut text, &layout, false).unwrap();
    assert_eq!(text, "0\t4\n1\t5\n2\t6\n3\t7\n");
    let tensor = Tensor::from_slice(&['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'], layout);
    text.clear();
    write_table(&mut text, &tensor, false).unwrap();
    assert_eq!(text, "a\te\nb\tf\nc\tg\nd\th\n");

    let slices = Layout::from_shape(int_tuple![1, 1, 2, 2]);
    text.clear();
    write_table(&mut text, &slices, false).unwrap();
    assert_eq!(
        text,
        "k = 0, p = 0\n0\nk = 1, p = 0\n1\nk = 0, p = 1\n2\nk = 1, p = 1\n3\n"
    );
}

#[test]
fn inverse_and_tv_use_colex_order_keep_first_and_leave_holes() {
    let layout = Layout::new(int_tuple![2, 2], int_tuple![0, 2]);
    let mut svg = String::new();
    let mut cells = [None; 6];
    write_svg_inv(&mut svg, &layout, (2, 3), &mut cells, SvgOptions::default()).unwrap();
    assert_eq!(cells, [Some(0), None, Some(2), None, None, None]);
    assert!(svg.contains("data-row=\"0\" data-col=\"1\""));
    svg.clear();
    write_svg_tv(&mut svg, &layout, (2, 3), &mut cells, SvgOptions::default()).unwrap();
    assert!(svg.contains(">T0</text>"));
    assert!(svg.contains(">V1</text>"));

    let sparse = Layout::new(int_tuple![2, 2], tuple![e![1], e![1]]);
    write_svg_inv(&mut svg, &sparse, (2, 3), &mut cells, SvgOptions::default()).unwrap();
    assert_eq!(cells, [Some(0), None, Some(1), None, Some(3), None]);
}

#[test]
fn html_keeps_all_sources_and_escapes_embedded_labels() {
    let layout = Layout::new(int_tuple![2, 2], int_tuple![0, 2]);
    let tensor = Tensor::from_slice(&["a", "b", "c"], layout);
    let mut html = String::new();
    let mut report = HtmlReport::new(&mut html).unwrap();
    report.add_layout("</script>\"", &layout).unwrap();
    report.add_tensor("Tensor", &tensor).unwrap();
    report.add_tv("Copy", &layout, (2, 3)).unwrap();
    report.finish().unwrap();
    assert!(html.contains(r#"\u003c/script\u003e\""#));
    assert!(html.contains(r#""cells":[[0],[0],[2],[2]]"#));
    assert!(html.contains(r#""cells":[[0,"a"],[0,"a"],[2,"c"],[2,"c"]]"#));
    assert!(html.contains(r#""cells":[[[0,0]],[[0,0]],[[0,1]],[[0,1]]]"#));
}

#[test]
fn svg_escapes_values_and_rejects_invalid_tiles_before_output() {
    let mut svg = String::new();
    let tensor = Tensor::from_slice(&["<a&b>"], Layout::new(1, 1));
    write_svg(&mut svg, &tensor, SvgOptions::default()).unwrap();
    assert!(svg.contains("&lt;a&amp;b&gt;"));
    let layout = Layout::new(3, 2);
    svg.clear();
    assert_eq!(
        write_svg_inv(
            &mut svg,
            &layout,
            (2, 2),
            &mut [None; 4],
            SvgOptions::default()
        ),
        Err(VisualizationError::OutsideTile { index: 2 }),
    );
    assert!(svg.is_empty());
    let layout = Layout::new(int_tuple![2, 2], tuple![f2(1), f2(3)]);
    write_svg(&mut svg, &layout, SvgOptions::default()).unwrap();
    assert!(svg.contains(">F3</text>"));
}

#[test]
fn svg_colors_tensor_cells_by_offset_and_propagates_writer_errors() {
    let tensor = Tensor::from_slice(&["a", "b", "c"], Layout::new(2, 2));
    let mut svg = String::new();
    write_svg_with_color(&mut svg, &tensor, SvgOptions::default(), bank_color_32x).unwrap();
    assert!(svg.contains("fill=\"rgb(255,175,128)\""));
    assert!(svg.contains(">c</text>"));

    struct Reject;
    impl core::fmt::Write for Reject {
        fn write_str(&mut self, _: &str) -> core::fmt::Result {
            Err(core::fmt::Error)
        }
    }
    assert_eq!(
        write_svg(&mut Reject, &tensor, SvgOptions::default()),
        Err(VisualizationError::Write),
    );
    assert_eq!(
        write_table(&mut Reject, &tensor, true),
        Err(VisualizationError::Write),
    );
    assert!(matches!(
        HtmlReport::new(&mut Reject),
        Err(VisualizationError::Write)
    ));
}

#[test]
fn empty_domains_and_invalid_geometry_are_handled_without_indexing() {
    let empty = Layout::new(int_tuple![0, 4], int_tuple![1, 0]);
    let mut out = String::new();
    write_table(&mut out, &empty, false).unwrap();
    assert!(out.is_empty());
    write_svg(&mut out, &empty, SvgOptions::default()).unwrap();
    assert!(!out.contains("data-row"));
    let mut scratch = [Some(5); 4];
    write_svg_inv(
        &mut out,
        &empty,
        (2, 2),
        &mut scratch,
        SvgOptions::default(),
    )
    .unwrap();
    assert_eq!(scratch, [None; 4]);

    let layout = Layout::from_shape(int_tuple![1, 1, 1]);
    out.clear();
    assert_eq!(
        write_svg(&mut out, &layout, SvgOptions::default()),
        Err(VisualizationError::UnsupportedRank(3)),
    );
    assert_eq!(
        write_svg_inv(
            &mut out,
            &layout,
            (0, 2),
            &mut scratch,
            SvgOptions::default()
        ),
        Err(VisualizationError::InvalidTile),
    );
    assert_eq!(
        write_svg_inv(
            &mut out,
            &layout,
            (4, 2),
            &mut scratch,
            SvgOptions::default()
        ),
        Err(VisualizationError::ScratchTooSmall { required: 8 }),
    );
    assert_eq!(
        write_svg_inv(
            &mut out,
            &layout,
            (i32::MAX, 2),
            &mut scratch,
            SvgOptions::default()
        ),
        Err(VisualizationError::GeometryOverflow),
    );
    assert!(out.is_empty());
}
