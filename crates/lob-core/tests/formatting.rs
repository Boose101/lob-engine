//! Display and Debug text of the public error and book types.

use lob_core::*;

#[test]
fn reject_reasons_have_display_text() {
    use RejectReason::*;
    for reason in [
        InvalidOrderId,
        DuplicateOrderId,
        InvalidPrice,
        InvalidQty,
        OrderNotFound,
        BookFull,
        PostOnlyWouldCross,
        FokInsufficientLiquidity,
    ] {
        assert!(!reason.to_string().is_empty(), "{reason:?}");
    }
}

#[test]
fn capacity_errors_have_display_text() {
    for error in [CapacityError::Zero, CapacityError::TooLarge] {
        assert!(!error.to_string().is_empty(), "{error:?}");
    }
}

#[test]
fn order_book_has_debug_text() {
    let book = OrderBook::new();
    let text = format!("{book:?}");
    assert!(text.starts_with("OrderBook"), "{text}");
}
