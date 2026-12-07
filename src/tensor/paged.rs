//! Logical rows mapped to contiguous segments of a physical page pool.
//!
//! [`PageTable::segment`] resolves a contiguous run of logical rows within one
//! physical page.
//!
//! # Main Interfaces
//!
//! - [`PageTable`]: Indexable logical-to-physical page mapping over an [`Accessor<int, Item = int>`].
//! - [`PageSegment`]: Contiguous physical-row span (`first_row`, `rows`) within a single page.
//!
//! # Usage
//!
//! ```
//! use noodle_cute::tensor::SliceAccessor;
//! use noodle_cute::tensor::paged::{PageSegment, PageTable};
//!
//! let pages = [3i32, 1i32];
//! let table = PageTable::new(SliceAccessor::new(&pages), 4, 2, 16);
//! assert_eq!(
//!     table.segment(2, 6, 8),
//!     Some(PageSegment { first_row: 3 * 4 + 2, rows: 2 })
//! );
//! assert_eq!(table.segment(8, 1, 8), None);
//! ```
//!
//! # Notes
//!
//! - [`PageTable::new`] requires `page_size > 0`, `physical_rows % page_size == 0`, and
//!   `entries <= int::MAX as uint + 1`.
//! - [`PageTable::segment`] returns `None` when `token >= len`, `count == 0`, the logical
//!   page index reaches or exceeds `entries`, or the loaded physical page ID is negative or
//!   out of range of the page pool.

use crate::integer::{int, uint};

use super::Accessor;

/// A run of rows within one physical page.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PageSegment {
    /// First physical row in the flattened page pool.
    pub first_row: uint,
    /// Number of contiguous logical rows in this segment.
    pub rows: uint,
}

/// An indexable table of physical page IDs for a single sequence.
#[derive(Clone, Copy, Debug)]
pub struct PageTable<A> {
    table: A,
    page_size: uint,
    entries: uint,
    physical_rows: uint,
}

impl<A: Accessor<int, Item = int>> PageTable<A> {
    /// Describes `entries` table entries and a pool containing complete physical pages.
    pub fn new(table: A, page_size: uint, entries: uint, physical_rows: uint) -> Self {
        assert!(
            page_size > 0 && physical_rows.is_multiple_of(page_size),
            "pool must contain complete pages"
        );
        assert!(
            entries <= int::MAX as uint + 1,
            "page table exceeds signed accessor offsets"
        );
        Self {
            table,
            page_size,
            entries,
            physical_rows,
        }
    }

    /// Resolves the longest prefix of `count` rows that fits in one page and within `len`.
    ///
    /// Returns `None` for an invalid token, unmapped page, or empty range.
    #[inline]
    pub fn segment(&self, token: uint, count: uint, len: uint) -> Option<PageSegment> {
        if token >= len || count == 0 {
            return None;
        }
        let logical_page = token / self.page_size;
        if logical_page >= self.entries {
            return None;
        }
        let page = self.table.load(logical_page as int);
        if page < 0 || page as uint >= self.physical_rows / self.page_size {
            return None;
        }
        let row = token % self.page_size;
        Some(PageSegment {
            first_row: page as uint * self.page_size + row,
            rows: count.min(len - token).min(self.page_size - row),
        })
    }
}
