use noodle_cute::tensor::SliceAccessor;
use noodle_cute::tensor::paged::{PageSegment, PageTable};

#[test]
fn segments_stop_at_page_and_sequence_boundaries() {
    let pages = PageTable::new(SliceAccessor::new(&[2, 0]), 2, 2, 6);
    assert_eq!(
        pages.segment(1, 4, 3),
        Some(PageSegment {
            first_row: 5,
            rows: 1,
        })
    );
    assert_eq!(
        pages.segment(2, 4, 3),
        Some(PageSegment {
            first_row: 0,
            rows: 1,
        })
    );
    assert_eq!(pages.segment(3, 4, 3), None);
}

#[test]
fn segments_reject_missing_and_invalid_pages() {
    let pages = PageTable::new(SliceAccessor::new(&[-1, 3]), 2, 2, 6);
    assert_eq!(pages.segment(0, 1, 6), None);
    assert_eq!(pages.segment(2, 1, 6), None);
    assert_eq!(pages.segment(4, 1, 6), None);
}

#[test]
fn physical_rows_can_span_the_unsigned_range() {
    let pages = PageTable::new(SliceAccessor::new(&[i32::MAX / 2]), 4, 1, u32::MAX - 3);
    assert_eq!(pages.segment(3, 1, 4), None);
    let pages = PageTable::new(SliceAccessor::new(&[i32::MAX / 2 - 1]), 4, 1, u32::MAX - 3);
    assert_eq!(
        pages.segment(3, 1, 4),
        Some(PageSegment {
            first_row: u32::MAX - 4,
            rows: 1
        })
    );
}
